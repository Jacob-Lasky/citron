# gem install: fetch the submodule commits this release pins (submodules.pin,
# written by rake gem), then build as a checkout does, with rake compile, into
# the gem's own build directory.
require 'fileutils'
require 'rbconfig'
require 'shellwords'

root = File.expand_path('../../../../..', __dir__)
File.readlines(File.join(__dir__, 'submodules.pin'), chomp: true).each do |line|
  path, url, commit = line.split
  dir = File.join(root, path)
  FileUtils.mkdir_p(dir)
  git = lambda do |*args, env: {}|
    system(env, 'git', *args, chdir: dir) or abort "citron: git #{args.join(' ')} failed in #{dir}"
  end
  git.('init', '-q')
  git.('remote', 'add', 'origin', url)
  git.('fetch', '-q', '--depth', '1', 'origin', commit)
  # Large files come from git lfs pull below, with the remote it needs.
  git.('checkout', '-q', 'FETCH_HEAD', env: {'GIT_LFS_SKIP_SMUDGE' => '1'})
  attributes = File.join(dir, '.gitattributes')
  git.('lfs', 'pull') if File.file?(attributes) && File.read(attributes).include?('filter=lfs')
end
File.write('Makefile', <<~MAKE)
  all:
  \tcd #{Shellwords.escape(root)} && #{Shellwords.escape(RbConfig.ruby)} -S rake compile
  install clean:
MAKE
