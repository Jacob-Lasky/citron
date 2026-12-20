require_relative 'base'
class Citron::Engine::Qwen4::RX7900XTX
  # Each target row predicts the token after its input. Keep the phase with
  # the request so restoring a cached prompt never restores another reply's phase.
  class LangFixPhase
    def initialize(vocab, ids)
      @markers = %w[<think> </think> <|im_start|> <|im_end|>].to_h do |tag|
        [Vocab.tokens(vocab, tag).fetch(0), tag == '<think>']
      end
      marker = ids.reverse_each.find { |id| @markers.key?(id) }
      @thinking = @markers.fetch(marker, false)
    end

    def consume(id)
      @thinking = @markers.fetch(id, @thinking)
    end
  end
end
