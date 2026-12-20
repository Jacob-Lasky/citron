require 'minitest/autorun'
require_relative '../ext/citron/engine/qwen4/rx7900xtx/workspace-shader'

class WorkspaceShaderTest < Minitest::Test
  # A loop advances through the first tensor. A conditional can instead
  # select a second tensor, then pass that address through workgroup memory.
  def test_signature_tracks_loop_carried_and_stored_addresses
    shader = <<~SPIRV
      %1 = OpTypeInt 32 0
      %2 = OpConstant %1 0
      %3 = OpConstant %1 1
      %4 = OpVariable %100 PushConstant
      %5 = OpAccessChain %101 %4 %2
      %6 = OpLoad %1 %5
      %7 = OpAccessChain %101 %4 %3
      %8 = OpLoad %1 %7
      %9 = OpPhi %1 %6 %102 %10 %103
      %10 = OpIAdd %1 %9 %3
      %11 = OpSelect %1 %104 %9 %8
      %12 = OpVariable %105 Workgroup
      OpStore %12 %11
      %13 = OpLoad %1 %12
      %14 = OpIAdd %1 %13 %3
    SPIRV
    defs = shader.scan(/^(%\d+) = (Op\w+)([^\n]*)/).to_h { |id,op,args| [id,[op,*args.split]] }
    terms = CitronWorkspaceShader.infer_terms(shader, defs, '%106')
    assert_equal [1,0], terms.fetch('%10')
    assert_equal [0,3], terms.fetch('%14')
  end

  def test_a_tensor_address_loaded_from_a_parameter_table_stays_dynamic
    shader = <<~SPIRV
      %1 = OpTypeInt 32 0
      %2 = OpConstant %1 0
      %3 = OpTypeStruct %1 %1
      %4 = OpTypeRuntimeArray %3
      %5 = OpTypeStruct %4
      %6 = OpTypePointer StorageBuffer %5
      %7 = OpVariable %6 StorageBuffer
      %8 = OpAccessChain %100 %7 %2 %2 %2
      %9 = OpLoad %1 %8
      %10 = OpIAdd %1 %9 %2
    SPIRV
    defs = shader.scan(/^(%\d+) = (Op\w+)([^\n]*)/).to_h { |id,op,args| [id,[op,*args.split]] }
    terms = CitronWorkspaceShader.infer_terms(shader, defs, '%106')
    assert_equal [0,CitronWorkspaceShader::OPAQUE], terms.fetch('%10')
  end

  def test_combining_addresses_marks_repeated_and_subtracted_bases_uncertain
    assert_equal [3,0], CitronWorkspaceShader.combine('OpIAdd', [[1,0],[2,0]])
    assert_equal [0,1], CitronWorkspaceShader.combine('OpIAdd', [[1,0],[1,0]])
    assert_equal [1,2], CitronWorkspaceShader.combine('OpISub', [[1,0],[2,0]])
    assert_equal [0,3], CitronWorkspaceShader.combine('OpIMul', [[1,0],[2,0]])
  end
end
