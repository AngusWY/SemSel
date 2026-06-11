import python
import LegacyPointsTo
import semmle.python.objects.ObjectAPI

private string getLocationId(Location loc) {
  result = loc.getFile().getRelativePath() + ":" +
           loc.getStartLine().toString() + ":" +
           loc.getStartColumn().toString() + ":" +
           loc.getEndLine().toString() + ":" +
           loc.getEndColumn().toString()
}

private predicate scopeInfo(AstNode node, string scopeName, int scopeStartLine) {
  exists(Function f |
    node.getScope() = f and
    scopeName = f.getName() and
    scopeStartLine = f.getLocation().getStartLine()
  )
  or
  not exists(Function f | node.getScope() = f) and
  scopeName = "<module>" and
  scopeStartLine = 0
}

private predicate propagationAssignment(AssignStmt assign, string targetName) {
  exists(Name target |
    assign.getATarget() = target and
    targetName = target.getId()
  )
}

private predicate isExplicitBreakpointCall(Call c) {
  c.getFunc() instanceof Name and
  c.getFunc().(Name).getId() = "getattr"
}

private predicate isResolvedCall(Call c) {
  exists(CallNode call, CallableValue callee |
    call.getLocation() = c.getLocation() and
    call.getFunction().(ControlFlowNodeWithPointsTo).pointsTo(callee)
  )
}

private predicate breakpointKindForCall(Call c, string breakpointKind) {
  isExplicitBreakpointCall(c) and
  breakpointKind = "dynamic_dispatch"
  or
  not isExplicitBreakpointCall(c) and
  not isResolvedCall(c) and
  c.getFunc() instanceof Name and
  breakpointKind = "unresolved_name"
  or
  not isExplicitBreakpointCall(c) and
  not isResolvedCall(c) and
  c.getFunc() instanceof Attribute and
  breakpointKind = "unresolved_attr"
  or
  not isExplicitBreakpointCall(c) and
  not isResolvedCall(c) and
  not c.getFunc() instanceof Name and
  not c.getFunc() instanceof Attribute and
  breakpointKind = "indirect_call"
}


private predicate isNonTaintPropagatingCall(Call c) {
  exists(string name |
    (
      c.getFunc() instanceof Name and name = c.getFunc().(Name).getId()
      or
      c.getFunc() instanceof Attribute and name = c.getFunc().(Attribute).getName()
    ) and
    name in [
      "len", "type", "isinstance", "issubclass", "id", "hash",
      "hasattr", "callable", "dir", "vars", "help",
      "abs", "round", "min", "max", "sum", "all", "any",
      "print", "repr",
      "startswith", "endswith", "isdigit", "isalpha", "isalnum",
      "isspace", "isupper", "islower", "istitle",
      "count", "index", "rindex", "find", "rfind",
      "debug", "info", "warning", "error", "critical", "exception",
      "enumerate", "zip", "range", "reversed", "sorted",
      "close", "flush", "seek", "tell"
    ]
  )
}

from
  string nodeType,
  string nodeId,
  string label,
  string filePath,
  int startLine,
  int endLine,
  string scopeName,
  int scopeStartLine,
  string breakpointKind
where
  exists(Function f |
    not f.isLambda() and
    nodeType = "method" and
    nodeId = getLocationId(f.getLocation()) and
    label = f.getName() and
    filePath = f.getLocation().getFile().getRelativePath() and
    startLine = f.getLocation().getStartLine() and
    endLine = f.getLocation().getEndLine() and
    scopeName = f.getName() and
    scopeStartLine = startLine and
    breakpointKind = ""
  )
  or
  exists(Function f, Parameter p |
    not f.isLambda() and
    (
      p = f.getAnArg()
      or p = f.getAKeywordOnlyArg()
      or p = f.getVararg()
      or p = f.getKwarg()
    ) and
    not p.isSelf() and
    nodeType = "parameter" and
    nodeId = getLocationId(p.getLocation()) and
    label = p.getName() and
    filePath = p.getLocation().getFile().getRelativePath() and
    startLine = p.getLocation().getStartLine() and
    endLine = p.getLocation().getEndLine() and
    scopeName = f.getName() and
    scopeStartLine = f.getLocation().getStartLine() and
    breakpointKind = ""
  )
  or
  exists(AssignStmt a, string targetName |
    propagationAssignment(a, targetName) and
    not exists(Call c | c = a.getValue()) and
    scopeInfo(a, scopeName, scopeStartLine) and
    nodeType = "propagation" and
    nodeId = getLocationId(a.getLocation()) and
    label = targetName and
    filePath = a.getLocation().getFile().getRelativePath() and
    startLine = a.getLocation().getStartLine() and
    endLine = a.getLocation().getEndLine() and
    breakpointKind = ""
  )
  or
  exists(Call c, Expr arg |
    (
      arg = c.getAnArg()
      or arg = c.getStarArg()
      or arg = c.getKwargs()
    ) and
    scopeInfo(arg, scopeName, scopeStartLine) and
    nodeType = "propagation" and
    nodeId = getLocationId(arg.getLocation()) and
    label = arg.toString() and
    filePath = arg.getLocation().getFile().getRelativePath() and
    startLine = arg.getLocation().getStartLine() and
    endLine = arg.getLocation().getEndLine() and
    breakpointKind = ""
  )
  or
  exists(Return r, Expr value |
    value = r.getValue() and
    scopeInfo(r, scopeName, scopeStartLine) and
    nodeType = "propagation" and
    nodeId = getLocationId(value.getLocation()) and
    label = value.toString() and
    filePath = value.getLocation().getFile().getRelativePath() and
    startLine = value.getLocation().getStartLine() and
    endLine = value.getLocation().getEndLine() and
    breakpointKind = ""
  )
  or
  exists(Attribute attr |
    scopeInfo(attr, scopeName, scopeStartLine) and
    nodeType = "propagation" and
    nodeId = getLocationId(attr.getLocation()) and
    label = attr.toString() and
    filePath = attr.getLocation().getFile().getRelativePath() and
    startLine = attr.getLocation().getStartLine() and
    endLine = attr.getLocation().getEndLine() and
    breakpointKind = ""
  )
  or
  exists(AssignStmt a, Call c, string targetName |
    propagationAssignment(a, targetName) and
    c = a.getValue() and
    scopeInfo(c, scopeName, scopeStartLine) and
    nodeType = "propagation" and
    nodeId = "prop_call_" + getLocationId(a.getLocation()) and
    label = targetName and
    filePath = a.getLocation().getFile().getRelativePath() and
    startLine = a.getLocation().getStartLine() and
    endLine = a.getLocation().getEndLine() and
    breakpointKind = ""
  )
  or
  exists(Call c, string gapKind |
    not isNonTaintPropagatingCall(c) and
    breakpointKindForCall(c, gapKind) and
    scopeInfo(c, scopeName, scopeStartLine) and
    nodeType = "breakpoint" and
    nodeId = getLocationId(c.getLocation()) and
    label = c.getFunc().toString() and
    filePath = c.getLocation().getFile().getRelativePath() and
    startLine = c.getLocation().getStartLine() and
    endLine = c.getLocation().getEndLine() and
    breakpointKind = gapKind
  )
  or
  exists(Call c |
    (
      isNonTaintPropagatingCall(c)
      or
      isResolvedCall(c)
      or
      not exists(string gapKind | breakpointKindForCall(c, gapKind))
    ) and
    scopeInfo(c, scopeName, scopeStartLine) and
    nodeType = "call_site" and
    nodeId = getLocationId(c.getLocation()) and
    label = c.getFunc().toString() and
    filePath = c.getLocation().getFile().getRelativePath() and
    startLine = c.getLocation().getStartLine() and
    endLine = c.getLocation().getEndLine() and
    breakpointKind = ""
  )
select nodeType, nodeId, label, filePath, startLine, endLine, scopeName, scopeStartLine, breakpointKind
