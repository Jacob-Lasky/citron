# Pack the three float32 tensors from the pinned LangFix v4 checkpoint.
require 'open3'
require 'tmpdir'

source, output = ARGV
if File.binread(source, 64).start_with?('version https://git-lfs.github.com/')
  abort 'Fetch the weights with git -C deps/qwen4-langfix lfs pull --include=langfix_v4.pt'
end

probe, intercept, penalties = 3.times.map do |i|
  data, status = Open3.capture2('unzip', '-p', source, "langfix_v4/data/#{i}", binmode: true)
  abort "Cannot extract LangFix tensor #{i}" unless status.success?
  data
end
row_size = 30 * 4
unless probe.bytesize == 2048 * row_size && intercept.bytesize == row_size && penalties.bytesize == 248320 * row_size
  abort 'Unexpected LangFix v4 tensor layout'
end

classes = {}
ids = String.new(capacity: 248320, encoding: Encoding::BINARY)
248320.times do |i|
  row = penalties.byteslice(i * row_size, row_size)
  ids << (classes[row] ||= classes.size)
end
abort 'Expected 18 LangFix token classes' unless classes.size == 18

# beta, gate_t0, gate_t1, gate_rho from langfix_v4/data.pkl at 4379164.
gate = [1.0, 0.9, 0.99, 0.1].pack('e4')
Dir.mktmpdir('langfix-', File.dirname(output)) do |dir|
  path = File.join(dir, 'langfix.bin')
  File.open(path, 'wb') { |f| f.write(probe, intercept, *classes.keys, gate, ids) }
  File.rename(path, output)
end
