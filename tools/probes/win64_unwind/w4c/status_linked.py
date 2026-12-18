"""W4N3 normal-path placement in linked PE code, without executing a probe."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from struct import unpack
import sys

import iced_x86 as ix

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE),str(HERE.parent)]
from inventory import require
from w1a_binary import Image

M, R, F, K = ix.Mnemonic, ix.Register, ix.FlowControl, ix.OpKind
OPS = {kind+"."+name for kind in ("FP16", "BF16")
       for name in "to_f32 from_f32 dot_f32 l2_squared_f32 add sub mul div fma".split()}


def _body(image, start):
    end = image.frames[start][0]
    return list(ix.Decoder(64, image.read(start, end-start, code=True), ip=start))


def _frame(image, ip):
    owners = [a for a,(b,_,_) in image.frames.items() if a <= ip < b]
    require(len(owners)==1, "status frame ownership")
    return owners[0]


def _label(image, op):
    if op.mnemonic==M.LEA and op.is_ip_rel_memory_operand:
        rva = op.ip_rel_memory_address
        try:
            tag,n,count = unpack("<III",image.read(rva,12))
            if tag==1 and 0<n==count<128:
                return image.read(rva+12,n).decode("ascii")
        except ValueError:
            pass


def _indirect(image, ops, j):
    # LLVM relative backend switch, eight enum values, offsets from table base.
    base,load,add,branch = ops[j-3:j+1]
    reg = branch.op0_register
    require(base.mnemonic==M.LEA and base.is_ip_rel_memory_operand
            and load.mnemonic==M.MOVSXD and load.memory_base==base.op0_register
            and load.memory_index_scale==4 and load.memory_displacement==0
            and add.mnemonic==M.ADD and add.op1_register==base.op0_register
            and reg==load.op0_register==add.op0_register and branch.mnemonic==M.JMP,
            "status indirect transfer")
    table = base.ip_rel_memory_address
    return tuple(table+x for x in unpack("<8i",image.read(table,32)))


def _graph(image, ops):
    graph = {}
    for j,op in enumerate(ops):
        flow = op.flow_control
        if flow==F.CONDITIONAL_BRANCH:
            edges = (op.next_ip,op.near_branch_target)
        elif flow==F.UNCONDITIONAL_BRANCH:
            edges = (op.near_branch_target,)
        elif flow==F.INDIRECT_BRANCH:
            edges = _indirect(image,ops,j)
        elif flow in (F.NEXT,F.CALL,F.INDIRECT_CALL):
            edges = (op.next_ip,)
        else:
            require(flow==F.RETURN or op.mnemonic==M.INT3, "status terminator")
            edges = ()
        graph[op.ip] = edges
    return graph


def _reachable(graph, start, stop=()):
    todo,seen = [start],set()
    while todo:
        ip = todo.pop()
        if ip not in seen:
            seen.add(ip)
            if ip not in stop:
                todo.extend(graph.get(ip,()))
    return seen


def _slot(op, displacement):
    return (op.memory_base==R.RBP and op.memory_index==R.NONE
            and op.memory_displacement==displacement)


def _control(ops, j, slot):
    read = ops[j+1]
    require(read.mnemonic==M.MOV and _slot(read,slot) and read.op1_kind==K.MEMORY,
            "status readback")
    j += 2
    if ops[j].mnemonic==M.MOV:
        mask,apply = ops[j:j+2]
        require(mask.immediate(1)==0xffffffc0 and apply.op1_register==mask.op0_register
                and apply.op0_register==ix.RegisterExt.full_register(read.op0_register),
                "status register mask")
        j += 1
    else:
        apply = ops[j]
        require(apply.immediate(1) & 0xffffffff==0xffffffc0 and apply.op0_register==read.op0_register,
                "status immediate mask")
    require(apply.mnemonic==M.AND and ops[j+1].op0_register==read.op0_register,
            "status control compare")
    return j+1


def _return(ops, before, after):
    """The two UInt32 results must reach EAX and EDX, in that order."""
    def load(op, reg, slot):
        return (op.mnemonic==M.MOV and op.op0_register==reg and op.op1_kind==K.MEMORY
                and _slot(op,slot))

    if ops[1].op0_kind==K.MEMORY:
        # Unoptimized builds first materialize the tuple on the stack.
        tmp = ops[1].memory_displacement
        slots = tmp,(tmp+4) % (1<<64)
        require(not set(slots)&{before,after} and tmp%4==0,"status return tuple overlap")
        for index,src in enumerate((before,after)):
            read,write = ops[index*2:index*2+2]
            require(load(read,R.EAX,src) and write.mnemonic==M.MOV and write.op0_kind==K.MEMORY
                    and _slot(write,slots[index]) and write.op1_register==R.EAX,"status return tuple")
        before,after = slots
        ops = ops[4:]
    require(load(ops[0],R.EAX,before) and load(ops[1],R.EDX,after)
            and ops[2].mnemonic==M.ADD and ops[2].op0_register==R.RSP
            and all(i.mnemonic==M.POP and i.op0_register in
                    (R.RBP,R.RSI,R.RDI,R.RBX) for i in ops[3:-1])
            and ops[-1].mnemonic==M.RET,"status return registers")


def _outer(image, sites):
    start = _frame(image,sites[0])
    ops = _body(image,start)
    indices = [j for j,op in enumerate(ops) if op.mnemonic in (M.STMXCSR,M.LDMXCSR)]
    require([ops[j].ip for j in indices]==sites and [ops[j].mnemonic for j in indices]==
            [M.STMXCSR,M.LDMXCSR,M.STMXCSR,M.STMXCSR,M.LDMXCSR],"status outer sites")
    a,b,c,d,e = indices
    slots = []
    for j,k in zip(indices,(a-1,b-2,b-1,d-1,e-1)):
        addr,op = ops[k],ops[j]
        offset = addr.memory_displacement
        require(addr.mnemonic==M.LEA and _slot(addr,offset) and offset%4==0
                and addr.op0_register==op.memory_base and op.memory_index==R.NONE
                and op.memory_displacement==0,"status local address")
        slots.append(offset)
    saved,clean,before,after,restore = slots
    init = ops[a-2]
    require(saved==restore and len(set(slots))==4 and init.mnemonic==M.MOV
            and _slot(init,clean) and init.immediate(1)==0x1f80 and c==b+1
            and ops[b].memory_base!=ops[c].memory_base and _slot(ops[c+1],before),
            "status sample slots")
    by_ip = {op.ip:i for i,op in enumerate(ops)}
    checks = [_control(ops,a,saved),c+1,_control(ops,d,after)]
    labels = ("unexpected controls","dirty entry","changed controls")
    errors,targets = {},set()
    for j,reason in zip(checks,labels):
        cmp,branch = ops[j:j+2]
        require(cmp.mnemonic==M.CMP and cmp.immediate(1)==0x1f80
                and branch.mnemonic in (M.JE,M.JNE),"status comparison")
        bad = branch.near_branch_target if branch.mnemonic==M.JNE else branch.next_ip
        good = branch.next_ip if branch.mnemonic==M.JNE else branch.near_branch_target
        if ops[by_ip[bad]].is_jmp_short_or_near:
            bad = ops[by_ip[bad]].near_branch_target
        k = by_ip[bad]
        require(_label(image,ops[k])==reason and ops[k].op0_register==R.RCX
                and ops[k+1].is_call_near,"status failed guard")
        targets.add(ops[k+1].near_branch_target)
        errors[branch.ip] = good
    require(len(targets)==1 and _terminal(image,next(iter(targets))),"status raise target")
    calls = [op for op in ops if op.is_call_near and op.near_branch_target not in targets]
    require(len(calls)==1,"status invoke")
    call = calls[0]
    expected = [a-2,a-1,a,checks[0],b-2,b-1,b,c,checks[1],by_ip[call.ip],d-1,d,checks[2],e-1,e]
    observed,seen,ip = [],set(),start
    while True:
        require(ip in by_ip and ip not in seen,"status outer control flow")
        seen.add(ip)
        j = by_ip[ip]
        op = ops[j]
        if c<j<d and ip!=call.ip:
            require(op.mnemonic in (M.MOV,M.MOVZX,M.CMP,M.JE,M.JNE,M.LEA,M.NOP,M.JMP),
                    "status unexpected work inside sample window")
        if j in expected:
            observed.append(j)
        if op.flow_control==F.RETURN:
            break
        if ip in errors:
            ip = errors[ip]
        elif op.is_jmp_short_or_near:
            ip = op.near_branch_target
        else:
            require(op.flow_control==F.NEXT or op.ip==call.ip,"status unexpected call or branch")
            ip = op.next_ip
    require(observed==expected,"status outer order")
    _return(ops[e+1:j+1],before,after)
    return start,call,targets.pop()


def _dispatch(image, ops, marker, label, inline, raises):
    """Check all reachable normal exits, preserving whether the sample was taken."""
    graph = _graph(image,ops)
    code = {i.ip:i for i in ops}
    if inline:
        address = next(i for i in ops if i.next_ip==marker.ip)
        require([ip for ip,edges in graph.items() if marker.ip in edges]==[address.ip],
                "status dispatch bypasses storage address")
    pending = [(ops[0].ip,False,False)]
    seen,finished = set(),False
    while pending:
        state = pending.pop()
        if state in seen:
            continue
        seen.add(state)
        ip,sampled,named = state
        require(ip in code,"status dispatch escape")
        op = code[ip]
        if ip==label:
            named = True
        if ip==marker.ip:
            require(not sampled and (inline or named),"status repeated or unnamed sample")
            sampled = True
        elif op.flow_control==F.INDIRECT_CALL:
            require(inline and named and sampled,"status premature callback")
        elif op.is_call_near:
            require(not sampled,"status call after sample")
            if op.near_branch_target==raises:
                continue
        if op.flow_control==F.RETURN or (ip==marker.ip and op.is_jmp_near):
            require(sampled,"status dispatch bypass")
            finished = True
        else:
            pending.extend((dst,sampled,named) for dst in graph[ip])
    require(finished and any(x[0]==label for x in seen),"status unreachable dispatch")


def _terminal(image, target):
    if target not in image.frames:
        return False
    body = _body(image,target)
    return (body[-1].mnemonic==M.INT3 and not any(i.flow_control in (F.RETURN,F.INDIRECT_BRANCH)
            or (i.is_jmp_short_or_near and not target<=i.near_branch_target<body[-1].next_ip)
            for i in body))


def _arms(image, invoke, links, raises, sink):
    ops = _body(image,invoke)
    graph = _graph(image,ops)
    # Only the installed-sink path is intended to produce a pre-trace sample.
    for op,branch in zip(ops,ops[1:]):
        if op.is_call_near and _terminal(image,op.near_branch_target):
            graph[op.ip] = ()
        if op.mnemonic==M.CMP and op.is_ip_rel_memory_operand and op.ip_rel_memory_address==sink:
            require(op.immediate(1)==0 and branch.mnemonic in (M.JE,M.JNE),"status trace choice")
            graph[branch.ip] = (branch.next_ip if branch.mnemonic==M.JE else branch.near_branch_target,)
    reachable = _reachable(graph,invoke)
    names,comparators = set(),set()
    for j,op in enumerate(ops):
        name = _label(image,op)
        if name not in OPS:
            continue
        require(op.ip in reachable,"status unreachable operation test")
        names.add(name)
        k = j+1
        if ops[k].mnemonic==M.CMP:
            require(ops[k].op0_register==R.RCX and ops[k].op1_register==op.op0_register
                    and ops[k+1].mnemonic==M.JE,"status identity comparison")
            dest = ops[k+1].near_branch_target
        else:
            while ops[k].mnemonic==M.MOV:
                k += 1
            require(ops[k].is_call_near and ops[k+1].mnemonic==M.TEST
                    and ops[k+1].op0_register==R.AL,"status name comparison")
            comparators.add(ops[k].near_branch_target)
            k += 2
            while ops[k].mnemonic in (M.MOV,M.MOVZX):
                k += 1
            branch = ops[k]
            require(branch.mnemonic in (M.JE,M.JNE),"status name branch")
            dest = branch.near_branch_target if branch.mnemonic==M.JNE else branch.next_ip
        seen = _reachable(graph,dest,links)
        require(seen<=graph.keys(),"status comparison escape")
        reached = {links[ip] for ip in links.keys() & seen}
        require(reached=={name},f"status operation arm {name}: {reached}")
    require(names==OPS and len(comparators)==1 and raises not in comparators,"status invoke names")


def _sink(image, ops, sample, storage):
    j = next(j for j,i in enumerate(ops) if i.ip==sample)
    addr,store = ops[j-1:j+1]
    require(addr.mnemonic==M.LEA and addr.is_ip_rel_memory_operand
            and addr.ip_rel_memory_address==storage and store.mnemonic==M.STMXCSR
            and store.memory_base==addr.op0_register and store.memory_index==R.NONE
            and store.memory_displacement==0,"status sample storage")
    post = ops[j+1:]
    if post[0].is_call_near:
        handler = _body(image,post[0].near_branch_target)
        reads = [i.ip_rel_memory_address for i in handler if i.is_ip_rel_memory_operand
                 and i.mnemonic==M.MOV]
        require(len(reads)==2 and reads[0]==reads[1]+8 and
                sum(i.flow_control==F.INDIRECT_CALL for i in handler)==2,"status trace handler")
        sink = reads[1]
    else:
        read,test,branch = post[:3]
        reg = read.op0_register
        callbacks = [i for i in post if i.flow_control==F.INDIRECT_CALL]
        require(read.mnemonic==M.MOV and read.is_ip_rel_memory_operand and test.mnemonic==M.TEST
                and reg==test.op0_register==test.op1_register and branch.mnemonic==M.JE
                and callbacks and all(i.op0_register==reg for i in callbacks),"status trace sink")
        sink = read.ip_rel_memory_address
    image.section(sink,8,writable=True)
    require(sink+8<=storage or storage+4<=sink,"status trace storage overlap")
    return sink


def _predicate(image, address, sink):
    """Recognize the three outlined tests of a non-null dispatch sink.

    S3 selects zero or the nonzero type tag. S4/M1 do the same via two
    read-only constants. M2/M3 combine sink presence with tag inequality.
    """
    steps = []
    for op in ix.Decoder(64,image.read(address,48,code=True),ip=address):
        args = []
        for i in range(op.op_count):
            kind = op.op_kind(i)
            if kind==K.REGISTER:
                args.append(op.op_register(i))
            elif kind==K.MEMORY:
                width = ix.MemorySizeExt.size(op.memory_size)
                require(op.is_ip_rel_memory_operand,"status trace predicate operand")
                if op.ip_rel_memory_address==sink and width==8:
                    args.append("sink")
                else:
                    require(width==4,"status trace predicate storage")
                    args.append(("literal",unpack("<I",image.read(op.ip_rel_memory_address,4))[0]))
            else:
                require(kind in (K.IMMEDIATE32,K.IMMEDIATE8TO64),"status trace predicate immediate")
                args.append(("literal",op.immediate(i)))
        if op.mnemonic==M.RET:
            require(not args,"status trace predicate return")
            break
        steps.append((op.mnemonic,*args))
    else:
        raise ValueError("status trace predicate extent")
    zero,tag = ("literal",0),("literal",907)
    read,test = (M.MOV,R.RAX,"sink"),(M.TEST,R.RAX,R.RAX)
    result = (M.SETNE,R.AL)
    require(steps in (
        [read,(M.XOR,R.ECX,R.ECX),test,(M.MOV,R.EAX,tag),(M.CMOVE,R.EAX,R.ECX),
         (M.TEST,R.EAX,R.EAX),result],
        [read,test,(M.MOV,R.EAX,zero),(M.MOV,R.ECX,tag),(M.CMOVE,R.ECX,R.EAX),
         (M.SUB,R.EAX,R.ECX),result],
        [(M.CMP,"sink",zero),(M.SETNE,R.CL),(M.MOV,R.EAX,zero),(M.CMP,tag,R.EAX),
         result,(M.AND,R.AL,R.CL)]),"status trace predicate expression")


def _guard(image, parent, edge, sink, inline):
    """Require the trace-enabled arm of the same sink to enter the named dispatcher."""
    ops = _body(image,parent)
    index = next(j for j,i in enumerate(ops) if i.ip==edge.ip)
    jumps = [j for j,i in enumerate(ops[:index]) if i.flow_control!=F.NEXT
             and not i.is_jmp_short_or_near]
    require(jumps,"status missing trace guard")
    j = jumps[-1]
    graph = _graph(image,ops)
    require(edge.ip in _reachable(graph,parent) and
            edge.ip not in _reachable(graph,parent,{ops[j-1 if inline else j-2].ip}),
            "status trace guard bypass")
    check,branch = ops[j-1:j+1]
    if inline:
        require(check.mnemonic==M.CMP and check.is_ip_rel_memory_operand
                and check.ip_rel_memory_address==sink and check.immediate(1)==0,"status sink guard")
    else:
        require(check.mnemonic==M.TEST and check.op0_register==R.AL and check.immediate(1)==1
                and ops[j-2].is_call_near,"status trace predicate")
        _predicate(image,ops[j-2].near_branch_target,sink)
    if branch.mnemonic==M.JNE:
        require(ops[j+1].is_jmp_short_or_near and branch.near_branch_target==ops[j+2].ip,
                "status trace arm")
        other = ops[j+1].near_branch_target
        first = j+2
    else:
        require(branch.mnemonic==M.JE,"status trace condition")
        other = branch.near_branch_target
        first = j+1
    require(other>edge.ip and all(i.flow_control==F.NEXT for i in ops[first:index]),
            "status trace fallback")


def _carry(ops, start, stop, raises):
    """Follow the exit word through a bounded forward slice of register and stack moves."""
    states = {start:{R.RDX}}
    for op in ops:
        if op.ip not in states or op.ip>=stop:
            continue
        values = states[op.ip].copy()
        if op.is_call_near and op.near_branch_target==raises:
            continue
        require(op.flow_control in (F.NEXT,F.CONDITIONAL_BRANCH,F.UNCONDITIONAL_BRANCH),
                "status exit comparison transfer")
        if op.mnemonic==M.PUSH or op.op0_register==R.RSP:
            require(not any(isinstance(key,tuple) for key in values),"status exit stack movement")
        if op.flow_control==F.NEXT and op.mnemonic not in (M.CMP,M.TEST,M.PUSH):
            require(op.mnemonic in (M.MOV,M.LEA,M.ADD,M.SUB,M.SETE,M.AND,M.XOR),
                    "status exit comparison operation")
            reg = ix.RegisterExt.full_register
            if op.op0_kind==K.MEMORY:
                offset = op.memory_displacement
                width = ix.MemorySizeExt.size(op.memory_size)
                require(op.mnemonic==M.MOV and op.memory_base==R.RSP and op.memory_index==R.NONE
                        and offset%4==0 and width in (4,8),"status exit comparison spill")
                for slot in range(offset,offset+width,4):
                    values.discard(("rsp",slot))
                if width==4 and op.op1_kind==K.REGISTER and reg(op.op1_register) in values:
                    values.add(("rsp",offset))
            else:
                dst = reg(op.op0_register)
                src = (("rsp",op.memory_displacement) if op.op1_kind==K.MEMORY
                       and op.memory_base==R.RSP and op.memory_index==R.NONE else reg(op.op1_register))
                carried = (op.mnemonic==M.MOV and ix.RegisterExt.size(op.op0_register)==4
                           and src in values)
                values.discard(dst)
                if carried:
                    values.add(dst)
        edges = [] if op.is_jmp_short_or_near else [op.next_ip]
        if op.flow_control!=F.NEXT:
            edges.append(op.near_branch_target)
        for address in edges:
            require(address>op.ip,"status exit comparison cycle")
            if address<=stop:
                states[address] = states.get(address,values) & values
    return states.get(stop,set())


def _comparison(image, ip, raises, outer, incoming):
    ops = _body(image,_frame(image,ip))
    by_ip = {op.ip:j for j,op in enumerate(ops)}
    cmp,branch = ops[by_ip[ip]:by_ip[ip]+2]
    # The sample leaves observe in EDX. In outlined shapes it must also
    # reach w4_end as the second argument, before any spill and reload.
    owner = ops[0].ip
    outer_calls = {op.ip for parent,op in incoming[outer]}
    if owner in {parent for parent,_ in incoming[outer]}:
        start = max(op.next_ip for op in ops if op.ip in outer_calls and op.ip<ip)
    else:
        require(len(incoming[owner])==1,"status exit comparison caller")
        parent,call = incoming[owner][0]
        caller = _body(image,parent)
        start = max(op.next_ip for op in caller if op.ip in outer_calls and op.ip<call.ip)
        require(R.RDX in _carry(caller,start,call.ip,raises),"status exit comparison argument")
        start = owner
    values = _carry(ops,start,ip,raises)
    require(cmp.op1_register in (R.EAX,R.EDX)
            and ix.RegisterExt.full_register(cmp.op1_register) in values and branch.mnemonic==M.JNE
            and branch.near_branch_target in by_ip,"status exit comparison")
    literal,call = ops[by_ip[branch.near_branch_target]:by_ip[branch.near_branch_target]+2]
    require(_label(image,literal)=="dispatch changed MXCSR" and literal.op0_register==R.RCX
            and call.is_call_near and call.near_branch_target==raises,"status comparison handler")


def verify(image_path, mode, sites):
    require(mode in ("S1","S2","S3","S4","M1","M2","M3"),"status mode")
    image = Image(image_path)
    storage = sites["storage"]
    image.section(storage,4,writable=True)
    outer,call,raises = _outer(image,sites["outer"])
    invoke = call.near_branch_target
    incoming = defaultdict(list)
    reads = []
    for start in image.frames:
        for op in _body(image,start):
            if (op.is_call_near or op.is_jmp_near) and op.near_branch_target in image.frames:
                incoming[op.near_branch_target].append((start,op))
            if op.mnemonic==M.CMP and op.is_ip_rel_memory_operand and op.ip_rel_memory_address==storage:
                reads.append(op.ip)
    require(len(reads)==1 and len(incoming[outer])==2 and len(incoming[invoke])==1,
            "status outer calls or storage readback")
    _comparison(image,reads[0],raises,outer,incoming)
    inline = mode in ("S1","S2")
    samples = sites["samples"]
    require(len(samples)==(len(OPS) if inline else 1),"status sample count")
    routes,sinks,links = {},set(),{}
    for sample in samples:
        owner = _frame(image,sample)
        ops = _body(image,owner)
        sinks.add(_sink(image,ops,sample,storage))
        if inline:
            uses = [(owner,next(i for i in ops if i.ip==sample))]
        else:
            require(all(op.flow_control==F.NEXT for op in ops if op.ip<sample),
                    "status transfer before shared sample")
            uses = incoming[owner]
        for traced,marker in uses:
            body = _body(image,traced)
            labels = [(i,_label(image,i)) for i in body if i.mnemonic==M.LEA]
            labels = [(i,n) for i,n in labels if n in OPS]
            require(len(labels)==1 and labels[0][0].op0_register==R.RCX,"status operation label")
            label,name = labels[0]
            _dispatch(image,body,marker,label.ip,inline,raises)
            require(len(incoming[traced])==1 and name not in routes,"status traced caller")
            parent,edge = incoming[traced][0]
            _guard(image,parent,edge,next(iter(sinks)),inline)
            entry = edge
            if parent!=invoke:
                require(len(incoming[parent])==1 and incoming[parent][0][0]==invoke,"status public caller")
                entry = incoming[parent][0][1]
            require(entry.ip not in links,"status shared invoke site")
            links[entry.ip] = name
            routes[name] = dict(invoke_site=entry.ip,dispatch_site=edge.ip,traced=traced,
                                label=label.ip,marker=marker.ip,sample=sample)
    require(routes.keys()==OPS and len(sinks)==1,"status dispatch or sink set")
    _arms(image,invoke,links,raises,next(iter(sinks)))
    return dict(mode=mode,image=sha256(image.data).hexdigest(),outer=outer,invoke=invoke,
                invoke_call=call.ip,storage=storage,comparison=reads[0],sink=sinks.pop(),
                operations=routes,qualification_credit=False,executed=False,
                holds=["live trace selection, callback identity and event count",
                       "helper semantics, switch bounds, exceptional paths and operand feasibility",
                       "observed MXCSR, numerical and route agreement"])
