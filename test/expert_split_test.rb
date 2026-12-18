require 'minitest/autorun'
require_relative '../lib/citron/metal'

class ExpertSplitTest < Minitest::Test
  Split = Citron::MetalTarget::ExpertSplit

  def setup
    @split = Split.new
  end

  def window(count,time,tokens=1)
    128.times do
      assert_equal count,@split.count
      @split.observe(tokens,time)
    end
  end

  def test_stops_two_splits_past_the_fastest_even_with_an_earlier_dip
    out,err = capture_io do
      [20,10,30,9,12,13].each_with_index { |time,i| window(i,time) }
      assert @split.settled
      assert_equal 3,@split.count
    end
    assert_empty out
    assert_equal 6,err.scan('Checking expert split').size
    assert_includes err,'Checking expert split 8 CPU / 0 GPU, 0.05 tok/s over 96 forwards'
    assert_includes err,'Settled on expert split 5 CPU / 3 GPU, 0.11 tok/s'
  end

  def test_ignores_the_first_32_forwards_of_each_split
    _,err = capture_io do
      window(0,2)
      32.times { @split.observe(1,1000) }
      96.times { @split.observe(1,1) }
      window(2,2)
      window(3,2)
    end
    assert @split.settled
    assert_equal 1,@split.count
    assert_includes err,'Settled on expert split 7 CPU / 1 GPU, 1.00 tok/s'
  end

  def test_counts_mtp_tokens_but_sizes_windows_in_forwards
    capture_io do
      window(0,10)
      window(1,15,2)
      window(2,11)
      window(3,12)
    end
    assert @split.settled
    assert_equal 1,@split.count
  end

  def test_all_peaks_including_boundaries
    capture_io do
      9.times do |peak|
        split = Split.new
        visits = Hash.new(0)
        (9*128).times do
          break if split.settled
          visits[split.count] += 1
          split.observe(1,1+(split.count-peak).abs)
        end
        assert split.settled
        assert_equal peak,split.count
        assert_equal (0..[peak+2,8].min).to_a,visits.keys
        assert_equal [128],visits.values.uniq
      end
    end
  end
end
