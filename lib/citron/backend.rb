module Citron
  MOLTENVK = RUBY_PLATFORM.include?('darwin') && ENV['CITRON_VULKAN'] == '1'
  METAL = RUBY_PLATFORM.include?('darwin') && !MOLTENVK
  CACHE_STORAGE = RUBY_PLATFORM.include?('darwin') ? :file : :ram
  NATIVE_BUILD = MOLTENVK ? 'build/citron-vulkan' : 'build/citron-native'
end
