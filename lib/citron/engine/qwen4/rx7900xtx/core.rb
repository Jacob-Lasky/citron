# The citron gem: the OpenAI helper and the prompt cache. Before it is
# installed, a checkout next to this repository will do.
begin
  require 'citron/open_ai'
rescue LoadError
  core = File.expand_path('../../../../../../citron/lib', __dir__)
  raise if $LOAD_PATH.include?(core) || !File.file?(File.join(core, 'citron/open_ai.rb'))
  $LOAD_PATH.push(core)
  retry
end
require 'citron/prompt_cache'
