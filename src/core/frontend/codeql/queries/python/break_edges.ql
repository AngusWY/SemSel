import python
import semmle.python.dataflow.new.DataFlow
import LegacyPointsTo
import semmle.python.objects.ObjectAPI

private string getLocationId(Location loc) {
  result = loc.getFile().getRelativePath() + ":" +
           loc.getStartLine().toString() + ":" +
           loc.getStartColumn().toString() + ":" +
           loc.getEndLine().toString() + ":" +
           loc.getEndColumn().toString()
}

private predicate hasSourceLocation(Location loc) {
  loc.getFile().getRelativePath() != ""
}

private predicate hasSourceNode(ControlFlowNode node) {
  hasSourceLocation(node.getLocation())
}

from
  string sourceId,
  string targetId,
  string edgeType,
  string edgeFamily
where
  exists(DataFlow::Node source, DataFlow::Node target |
    DataFlow::localFlowStep(source, target) and
    sourceId = getLocationId(source.getLocation()) and
    targetId = getLocationId(target.getLocation()) and
    edgeType = "data_flow" and
    edgeFamily = "local_data_flow"
  )
  or
  exists(CallNode call, ControlFlowNode arg |
    (
      arg = call.getAnArg()
      or arg = call.getStarArg()
      or arg = call.getKwargs()
    ) and
    hasSourceNode(arg) and
    hasSourceNode(call) and
    sourceId = getLocationId(arg.getLocation()) and
    targetId = getLocationId(call.getLocation()) and
    edgeType = "data_flow" and
    edgeFamily = "call_argument_to_call"
  )
  or
  exists(CallNode call, CallableValue callee, int index, ControlFlowNode arg, NameNode param |
    call.getFunction().(ControlFlowNodeWithPointsTo).pointsTo(callee) and
    arg = callee.getArgumentForCall(call, index) and
    param = callee.getParameter(index) and
    hasSourceNode(arg) and
    hasSourceLocation(param.getLocation()) and
    sourceId = getLocationId(arg.getLocation()) and
    targetId = getLocationId(param.getLocation()) and
    edgeType = "data_flow" and
    edgeFamily = "call_argument_to_parameter"
  )
  or
  exists(AssignStmt assign, Call call |
    call = assign.getValue() and
    hasSourceLocation(call.getLocation()) and
    hasSourceLocation(assign.getLocation()) and
    sourceId = getLocationId(call.getLocation()) and
    targetId = "prop_call_" + getLocationId(assign.getLocation()) and
    edgeType = "data_flow" and
    edgeFamily = "call_result"
  )
  or
  exists(AssignStmt assign, Expr target, Expr value |
    target = assign.getATarget() and
    value = assign.getValue() and
    hasSourceLocation(value.getLocation()) and
    hasSourceLocation(target.getLocation()) and
    sourceId = getLocationId(value.getLocation()) and
    targetId = getLocationId(target.getLocation()) and
    edgeType = "data_flow" and
    edgeFamily = "assignment_rhs_to_lhs"
  )
  or
  exists(Return ret, Expr value |
    value = ret.getValue() and
    hasSourceLocation(value.getLocation()) and
    hasSourceLocation(ret.getLocation()) and
    sourceId = getLocationId(value.getLocation()) and
    targetId = getLocationId(ret.getLocation()) and
    edgeType = "data_flow" and
    edgeFamily = "resolved_return_to_callsite"
  )
  or
  exists(CallNode call, CallableValue callee |
    call.getFunction().(ControlFlowNodeWithPointsTo).pointsTo(callee) and
    hasSourceNode(call) and
    hasSourceLocation(callee.getScope().getLocation()) and
    sourceId = getLocationId(call.getLocation()) and
    targetId = getLocationId(callee.getScope().getLocation()) and
    edgeType = "call" and
    edgeFamily = "call_resolution"
  )
select sourceId, targetId, edgeType, edgeFamily
