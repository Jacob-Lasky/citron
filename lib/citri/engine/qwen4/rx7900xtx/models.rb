require_relative 'base'
require_relative 'core'

class Citri::Engine::Qwen4::RX7900XTX
  # Models named by -m, fetched from the Hugging Face Hub into its cache.
  # The second shard of each target is ISTA-DASLab's shared n-gram table,
  # which the Hub keeps under its own name; a link next to the first shard
  # gives it the name the loaders look for.
  module Models
    REPO = 'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF'
    NGRAM = 'ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf'
    MMPROJ = 'mmproj-Qwen4-35B-A3B-BF16.gguf'
    # gufo-org's BF16 conversion of RadixArk's drafter; DraftGraph loads its
    # matrices as Q8_0.
    DRAFT_REPO = 'gufo-org/Qwen4-35B-A3B-DFlash2-GGUF'
    DRAFT = 'Qwen4-35B-A3B-DFlash2-BF16.gguf'
    PRESETS = {
      'ista:iq3xxs' => 'Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf',
      'ista:q4ks' => 'Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf'
    }.freeze
    DEFAULT = 'ista:iq3xxs'

    module_function

    # Returns local paths for the target, the drafter and the projector.
    # draft and vision: nil takes the preset's, true requires it, false
    # turns it off; a draft or mmproj path is used as given.
    def resolve(model, draft, vision, mmproj)
      first = PRESETS[model]
      unless first
        raise ArgumentError, "model not found: #{model} (presets: #{PRESETS.keys.join(', ')})" unless File.file?(model)
        raise ArgumentError, '--enable-draft needs a preset model; give --draft FILE' if draft == true
        raise ArgumentError, '--enable-vision needs a preset model; give --mmproj FILE' if vision == true && !mmproj
        return [model, draft.is_a?(String) ? draft : nil, vision == false ? nil : mmproj]
      end
      target = Citri::HFCache.fetch(REPO, first)
      ngram = Citri::HFCache.fetch(REPO, NGRAM)
      shard = target.sub(/-00001-of-00002\.gguf\z/, '-00002-of-00002.gguf')
      begin
        File.symlink(Citri::HFCache.relative(ngram, File.dirname(shard)), shard) unless File.exist?(shard)
      rescue Errno::EEXIST
        # Another process linked it first.
      end
      draft = Citri::HFCache.fetch(DRAFT_REPO, DRAFT) unless draft == false || draft.is_a?(String)
      mmproj ||= Citri::HFCache.fetch(REPO, MMPROJ) unless vision == false
      [target, draft || nil, vision == false ? nil : mmproj]
    end
  end
end
