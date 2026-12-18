require 'minitest/autorun'
require_relative '../lib/citron/server'

class DecodeOptionsTest < Minitest::Test
  def setup
    skip 'Metal CLI only' unless Citron::METAL
  end

  def parse(*args)
    saved = ARGV.dup
    ARGV.replace(['--model','unused.gguf',*args])
    owner,method = args.include?('--listen') ? [Citron::Server,:listen] : [Citron::Generation,:run]
    result = nil
    original = owner.method(method)
    owner.define_singleton_method(method) { |*_,**options| result = options }
    load File.expand_path('../bin/citron',__dir__)
    result.slice(:gpu_experts,:gpu_dense,:cpu_threads)
  ensure
    owner.define_singleton_method(method,original) if original
    ARGV.replace(saved)
  end

  def test_hybrid_defaults_and_overrides
    assert_equal({gpu_experts: :auto,gpu_dense: :auto},parse)
    assert_equal({gpu_experts:3.7,gpu_dense: :auto},parse('--hybrid-experts','3.7','--mtp'))
    assert_equal({gpu_experts: :auto,gpu_dense:2},parse('--hybrid-dense','2','--listen'))
    assert_equal({gpu_experts:0,gpu_dense:0},parse('--decode','hybrid','--hybrid-experts','0','--hybrid-dense','0'))
    assert_equal({gpu_experts:3.7,gpu_dense:2},parse('--listen','--hybrid-experts','3.7','--hybrid-dense','2'))
  end

  def test_cpu_and_gpu
    assert_equal({cpu_threads: :auto,gpu_experts:0},parse('--decode','cpu'))
    assert_equal({cpu_threads:false},parse('--decode','gpu'))
  end

  def test_invalid_combinations
    [%w[--decode cpu --hybrid-dense auto],%w[--hybrid-experts 0 --decode gpu],
     %w[--decode 4],%w[--hybrid-experts -1],%w[--hybrid-experts 8.1],
     %w[--hybrid-dense 0.5],%w[--hybrid-dense 9],%w[--cpu-threads 1 --hybrid-experts 1]].each do |args|
      capture_io do
        error = assert_raises(SystemExit) { parse(*args) }
        refute error.success?
      end
    end
  end
end
