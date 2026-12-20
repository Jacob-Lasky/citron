ext = 'ext/citron/engine/qwen4/rx7900xtx'

Gem::Specification.new do |s|
  s.name = 'citron-qwen4-rx7900xtx'
  s.version = '0.1.0'
  s.summary = 'Citron engine for Qwen4-35B-A3B on the Radeon RX 7900 XTX (Vulkan, RDNA3)'
  s.description = 'Installing builds the engine: it fetches the pinned llama.cpp and Qwen4 LangFix commits and needs ' \
                  'Git with Git LFS, CMake, C and C++ compilers with OpenMP, Vulkan headers and loader, and glslc.'
  s.authors = ['Kazuho Oku']
  s.license = 'MIT'
  s.required_ruby_version = '>= 3.2'
  raise "Run rake gem to pin the submodules in #{ext}/submodules.pin" unless File.file?("#{ext}/submodules.pin")
  s.files = Dir['lib/**/*.rb', "#{ext}/**/*", 'shaders/**/*', 'src/**/*', 'Rakefile', 'LICENSE', 'README.md']
  s.extensions = ["#{ext}/extconf.rb"]
  s.add_dependency 'citron', '~> 0.1'
end
