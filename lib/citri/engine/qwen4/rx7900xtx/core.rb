# The citri gem: the OpenAI helper and the prompt cache. Before it is
# installed, a checkout next to this repository will do.
begin
  require 'citri/open_ai'
rescue LoadError
  core = File.expand_path('../../../../../../citri/lib', __dir__)
  raise if $LOAD_PATH.include?(core) || !File.file?(File.join(core, 'citri/open_ai.rb'))
  $LOAD_PATH.push(core)
  retry
end
require 'citri/prompt_cache'
require 'citri/hf_cache'
