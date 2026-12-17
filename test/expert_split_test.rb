require 'minitest/autorun'
require_relative '../lib/citron/metal'

class ExpertSplitTest < Minitest::Test
  Split = Citron::MetalTarget::ExpertSplit

  def setup
    @split = Split.new
  end

  def window(count,time,tokens=1)
    32.times do
      assert_equal count,@split.count
      @split.observe(tokens,time)
    end
  end

  def test_scans_past_a_dip_and_pools_both_windows_for_the_three_fastest
    out,err = capture_io do
      [20,10,30,9,12,13].each_with_index { |time,i| window(i,time) }
      window(3,10)
      window(1,11)
      # Four wins the second window alone but loses to three over both.
      window(4,8)
      assert @split.settled
      assert_equal 3,@split.count
    end
    assert_empty out
    assert_equal 9,err.scan('Checking expert split').size
    assert_includes err,'Checking expert split 8 CPU / 0 GPU, 0.05 tok/s over 32 forwards'
    assert_includes err,'Checking expert split 4 CPU / 4 GPU, 0.10 tok/s over 64 forwards'
    assert_includes err,'Settled on expert split 5 CPU / 3 GPU, 0.11 tok/s'
  end

  def test_counts_mtp_tokens_but_sizes_windows_in_forwards
    capture_io do
      window(0,10)
      window(1,15,2)
      window(2,11)
      window(3,12)
      window(1,15,2)
      window(0,10)
      window(2,11)
    end
    assert @split.settled
    assert_equal 1,@split.count
  end

  def test_all_peaks_including_boundaries
    capture_io do
      9.times do |peak|
        split = Split.new
        visits = Hash.new(0)
        384.times do
          break if split.settled
          visits[split.count] += 1
          split.observe(1,1+(split.count-peak).abs)
        end
        assert split.settled
        assert_equal peak,split.count
        assert_equal (0..[peak+2,8].min).to_a,visits.keys
        assert_equal 3,visits.values.count(64)
        assert_equal 64,visits[peak]
      end
    end
  end

  def test_restarts_from_zero_on_a_sustained_change_in_either_direction
    [8,12].each do |rate|
      split = Split.new
      _,err = capture_io do
        384.times do
          break if split.settled
          split.observe(1,1+(split.count-6).abs)
        end
        assert_equal 6,split.count
        # Two changed windows out of three suffice after the baseline.
        [10,10,10,10,10,rate].each { |r| 32.times { split.observe(r,1) } }
        assert split.settled
        32.times { split.observe(rate,1) }
        refute split.settled
        assert_equal 0,split.count
        192.times { split.observe(1,1+split.count) }
        assert split.settled
        assert_equal 0,split.count
        [10,10,10,10,1,10,10,10].each { |r| 32.times { split.observe(r,1) } }
        assert split.settled
      end
      assert_equal 1,err.scan('Restarting expert split search').size
      assert_includes err,"10.00 to #{rate}.00 tok/s"
    end
  end
end
