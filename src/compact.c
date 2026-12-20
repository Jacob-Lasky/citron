// A tile covers 1,024 weights. Each 32-bit plane has one word per lane.
// The metadata shared by multiple lanes follows the planes. Every tile
// occupies exactly as many bytes as its GGUF source blocks.
#include <stdint.h>
#include <string.h>
#include "weights.h"
#define GGML_COMMON_DECL_C
#include "ggml-common.h"

static uint32_t word(const void *p) {
    uint32_t v;
    memcpy(&v,p,4);
    return v;
}

static void k_tile(int type, const uint8_t *src, uint32_t *dst, int size) {
    for (int r=0;r<4;r++) {
        const uint8_t *b=src+r*size;
        int five=type==GGML_TYPE_Q5_K, six=type==GGML_TYPE_Q6_K;
        if (six) {
            memcpy(dst+192+4*r,b+192,16);
            memcpy((uint8_t *)(dst+208)+2*r,b+208,2);
        } else {
            memcpy(dst+(five ? 160 : 128)+4*r,b,16);
        }
        for (int g=0;g<8;g++) {
            uint32_t *lane=dst+r*8+g;
            uint32_t high[2]={0};
            for (int j=0;j<8;j++) {
                const uint8_t *ql=six ? b+64*(g/4)+32*(g%2) : b+(five ? 48 : 16)+32*(g/2);
                int shift=4*(six ? (g/2)%2 : g%2);
                uint32_t low=(word(ql+4*j)>>shift)&0x0f0f0f0fu;
                if (j%2==0) lane[32*(j/2)]=low;
                else lane[32*(j/2)]|=low<<4;
                if (six) high[j/4]|=((word(b+128+32*(g/4)+4*j)>>(2*(g%4)))&0x03030303u)<<(2*(j%4));
                if (five) high[0]|=((word(b+16+4*j)>>g)&0x01010101u)<<j;
            }
            if (five || six) lane[128]=high[0];
            if (six) lane[160]=high[1];
        }
    }
}

static void grid_tile(int type,const uint8_t *src,uint32_t *dst,int size) {
    int three=type==GGML_TYPE_IQ3_S || type==GGML_TYPE_IQ3_XXS;
    int planes=three ? 96 : 64;
    uint8_t *meta=(uint8_t *)(dst+planes);
    for (int r=0;r<4;r++) {
        const uint8_t *b=src+r*size;
        memcpy(meta+2*r,b,2);
        if (type==GGML_TYPE_IQ2_S || type==GGML_TYPE_IQ3_S) {
            memcpy(meta+8+8*r,b+66,8);
            if (three) memcpy(meta+40+4*r,b+106,4);
            else memcpy(meta+40+8*r,b+74,8);
        }
        if (type==GGML_TYPE_IQ2_XS) memcpy(meta+8+8*r,b+66,8);
        for (int g=0;g<8;g++) {
            uint32_t *lane=dst+8*r+g;
            if (type==GGML_TYPE_IQ2_XS) {
                uint32_t lo=0,signs=0;
                for (int j=0;j<4;j++) {
                    uint16_t code;
                    memcpy(&code,b+2+8*g+2*j,2);
                    lo|=(uint32_t)(code&255)<<(8*j);
                    signs|=(uint32_t)((code>>9)|((code&256)>>1))<<(8*j);
                }
                lane[0]=lo;
                lane[32]=signs;
            } else if (type==GGML_TYPE_IQ2_XXS || type==GGML_TYPE_IQ3_XXS) {
                lane[0]=word(b+2+8*g);
                if (three) lane[64]=word(b+6+8*g);
                uint32_t aux=word(b+(three ? 66+4*g : 6+8*g)),signs=0;
                for (int j=0;j<4;j++)
                    signs|=(((aux>>(7*j))&127)|(((aux>>(28+j))&1)<<7))<<(8*j);
                lane[32]=signs;
            } else {
                lane[0]=word(b+2+(three ? 8 : 4)*g);
                lane[32]=word(b+(three ? 74 : 34)+4*g);
                if (three) lane[64]=word(b+6+8*g);
            }
        }
    }
}

int citri_compact_tiles(int type,const uint8_t *src,uint32_t *dst,int cols,int rows) {
    switch (type) {
    case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
    case GGML_TYPE_Q8_0: case GGML_TYPE_IQ4_XS: case GGML_TYPE_IQ2_XS:
    case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ3_XXS: break;
    default: return -1;
    }
    if (cols%256 || rows%4) return -1;
    size_t block_bytes=ggml_type_size(type);
    size_t tile_bytes=(1024/ggml_blck_size(type))*block_bytes;
    #pragma omp parallel for num_threads(4) if(rows >= 16) schedule(static)
    for (int tile=0;tile<rows*(cols/256)/4;tile++) {
        const uint8_t *in=src+tile*tile_bytes;
        uint32_t packed[272];
        if (type==GGML_TYPE_Q8_0) {
            const block_q8_0 *b=(const block_q8_0 *)in;
            for (int lane=0;lane<32;lane++) {
                memcpy((uint8_t *)(packed+256)+2*lane,&b[lane].d,2);
                for (int j=0;j<8;j++) packed[32*j+lane]=word(b[lane].qs+4*j);
            }
        } else if (type==GGML_TYPE_IQ4_XS) {
            const block_iq4_xs *b=(const block_iq4_xs *)in;
            for (int r=0;r<4;r++) {
                memcpy(packed+128+2*r,&b[r],8);
                for (int g=0;g<8;g++)
                    for (int j=0;j<4;j++) packed[32*j+8*r+g]=word(b[r].qs+16*g+4*j);
            }
        } else if (type==GGML_TYPE_Q4_K || type==GGML_TYPE_Q5_K || type==GGML_TYPE_Q6_K) {
            k_tile(type,in,packed,block_bytes);
        } else {
            grid_tile(type,in,packed,block_bytes);
        }
        memcpy((uint8_t *)dst+tile*tile_bytes,packed,tile_bytes);
    }
    return 0;
}
