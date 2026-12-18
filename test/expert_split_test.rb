require 'minitest/autorun'
require_relative '../lib/citron/metal'

class ExpertSplitTest < Minitest::Test
  Split = Citron::MetalTarget::ExpertSplit

  def window(count,expert,dense=expert)
    assert_equal count,@split.count
    assert_equal count,@split.dense
    refute 127.times.any? { @split.observe(expert,dense) }
    assert @split.observe(expert,dense)
  end

  def test_stops_two_splits_past_both_minima_even_with_an_earlier_dip
    @split = Split.new
    out,err = capture_io do
      [20,10,30,9,12,13].each_with_index { |time,i| window(i,time,10+(i-1).abs) }
      assert @split.settled
      assert_equal 3,@split.count
      assert_equal 1,@split.dense
    end
    assert_empty out
    assert_equal 6,err.scan('Checking GPU split').size
    assert_includes err,'Settled on GPU split 3/8 experts, 1/8 dense'
  end

  def test_ignores_the_first_32_forwards_of_each_split
    @split = Split.new
    capture_io do
      window(0,2)
      32.times { @split.observe(1000,1000) }
      96.times { @split.observe(1,1) }
      window(2,2)
      window(3,2)
    end
    assert @split.settled
    assert_equal [1,1],[@split.count,@split.dense]
  end

  def test_mtp_fits_only_the_immediate_neighbors
    capture_io do
      { [8,10,6,7,9]=>2.3, [9,7,6,10,8]=>1.7, [9,7,6,7,8]=>2 }.each do |times,expected|
        @split = Split.new(mtp:true)
        times.each_with_index { |t,i| window(i,t,i+1) }
        assert @split.settled
        assert_equal [expected,0],[@split.count,@split.dense]
      end
    end
  end

  def test_fixed_expert_share_only_sweeps_dense
    split = Split.new(mtp:true,experts:3.7)
    capture_io do
      4.times do |i|
        assert_equal [3.7,i],[split.count,split.dense]
        128.times { split.observe(10-i,1+(i-1).abs) }
      end
    end
    assert split.settled
    assert_equal [3.7,1],[split.count,split.dense]
  end

  def test_fixed_dense_share_only_sweeps_experts
    split = Split.new(dense:0)
    capture_io do
      4.times do |i|
        assert_equal [i,0],[split.count,split.dense]
        128.times { split.observe(1+(i-1).abs,10-i) }
      end
    end
    assert split.settled
    assert_equal [1,0],[split.count,split.dense]
  end

  def test_both_fixed_skip_the_search
    split = Split.new(experts:0,dense:0)
    assert split.settled
    assert_equal [0,0],[split.count,split.dense]
  end

  def test_all_peaks_including_boundaries
    capture_io do
      9.times do |peak|
        @split = Split.new(mtp:true)
        last = [[peak,8-peak].max+2,8].min
        (0..last).each { |i| window(i,1+(i-peak).abs,1+(i-(8-peak)).abs) }
        assert @split.settled
        assert_equal [peak,8-peak],[@split.count,@split.dense]
      end
    end
  end
end
