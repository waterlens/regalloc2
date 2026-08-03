/*
 * Released under the terms of the Apache 2.0 license with LLVM
 * exception. See `LICENSE` for details.
 */

//! Tests for control-phi (shared local function) region support, in
//! both `Packed` (Level 2) and `Ambient` (Level 1) payload modes.

use crate::checker::Checker;
use crate::control_phi::ControlPhiAnalysis;
use crate::indexset::IndexSet;
use crate::{
    ion::{data_structures::Env, publish_control_phi_demotions, Ctx},
    FxHashSet,
};
use crate::{
    Algorithm, Block, ControlPhiMode, ControlPhiRegion, Function, Inst, InstRange, MachineEnv,
    Operand, Output, PReg, PRegSet, RegAllocError, RegClass, RegallocOptions, VReg,
};
use alloc::vec;
use alloc::vec::Vec;

// ---------------------------------------------------------------
// A small hand-construction Function implementation.
// ---------------------------------------------------------------

#[derive(Clone, Debug, Default)]
struct TInst {
    is_branch: bool,
    is_ret: bool,
    operands: Vec<Operand>,
}

#[derive(Clone, Debug, Default)]
struct TBlock {
    insts: Vec<TInst>,
    params: Vec<VReg>,
    succs: Vec<Block>,
    preds: Vec<Block>,
    /// Branch args per successor (parallel to `succs`).
    args: Vec<Vec<VReg>>,
}

#[derive(Clone, Debug, Default)]
struct TestFunc {
    blocks: Vec<TBlock>,
    /// Materialized instruction list (block-major).
    insts: Vec<TInst>,
    ranges: Vec<InstRange>,
    num_vregs: usize,
    regions: Vec<ControlPhiRegion>,
}

impl TestFunc {
    fn builder() -> TestFuncBuilder {
        TestFuncBuilder::default()
    }
}

#[derive(Default)]
struct TestFuncBuilder {
    f: TestFunc,
}

impl TestFuncBuilder {
    fn block(&mut self) -> Block {
        let b = Block::new(self.f.blocks.len());
        self.f.blocks.push(TBlock::default());
        b
    }

    fn vreg(&mut self, class: RegClass) -> VReg {
        let v = VReg::new(self.f.num_vregs, class);
        self.f.num_vregs += 1;
        v
    }

    fn params(&mut self, block: Block, params: &[VReg]) {
        self.f.blocks[block.index()].params = params.to_vec();
    }

    fn inst(&mut self, block: Block, operands: &[Operand]) {
        self.f.blocks[block.index()].insts.push(TInst {
            is_branch: false,
            is_ret: false,
            operands: operands.to_vec(),
        });
    }

    fn branch(&mut self, block: Block) {
        self.f.blocks[block.index()].insts.push(TInst {
            is_branch: true,
            is_ret: false,
            operands: vec![],
        });
    }

    fn ret(&mut self, block: Block, operands: &[Operand]) {
        self.f.blocks[block.index()].insts.push(TInst {
            is_branch: false,
            is_ret: true,
            operands: operands.to_vec(),
        });
    }

    /// Add edge `from`→`to` carrying `args` for `to`'s blockparams.
    /// Edges must be added in the branch's successor order.
    fn edge(&mut self, from: Block, to: Block, args: &[VReg]) {
        self.f.blocks[from.index()].succs.push(to);
        self.f.blocks[from.index()].args.push(args.to_vec());
        self.f.blocks[to.index()].preds.push(from);
    }

    fn region(
        &mut self,
        entry: Block,
        dispatch: Block,
        blocks: &[Block],
        callsites: &[(Block, u32)],
        arms: &[(u32, Block)],
    ) {
        self.f.regions.push(ControlPhiRegion {
            entry,
            dispatch,
            blocks: blocks.to_vec(),
            callsites: callsites.to_vec(),
            arms: arms.to_vec(),
        });
    }

    fn finish(mut self) -> TestFunc {
        for b in 0..self.f.blocks.len() {
            let start = self.f.insts.len();
            let insts = core::mem::take(&mut self.f.blocks[b].insts);
            self.f.insts.extend(insts);
            let end = self.f.insts.len();
            assert!(end > start, "block {} must have a terminator", b);
            self.f
                .ranges
                .push(InstRange::new(Inst::new(start), Inst::new(end)));
        }
        self.f
    }
}

impl Function for TestFunc {
    fn num_insts(&self) -> usize {
        self.insts.len()
    }
    fn num_blocks(&self) -> usize {
        self.blocks.len()
    }
    fn entry_block(&self) -> Block {
        Block::new(0)
    }
    fn block_insns(&self, block: Block) -> InstRange {
        self.ranges[block.index()]
    }
    fn block_succs(&self, block: Block) -> &[Block] {
        &self.blocks[block.index()].succs
    }
    fn block_preds(&self, block: Block) -> &[Block] {
        &self.blocks[block.index()].preds
    }
    fn block_params(&self, block: Block) -> &[VReg] {
        &self.blocks[block.index()].params
    }
    fn is_ret(&self, insn: Inst) -> bool {
        self.insts[insn.index()].is_ret
    }
    fn is_branch(&self, insn: Inst) -> bool {
        self.insts[insn.index()].is_branch
    }
    fn branch_blockparams(&self, block: Block, _insn: Inst, succ_idx: usize) -> &[VReg] {
        &self.blocks[block.index()].args[succ_idx]
    }
    fn inst_operands(&self, insn: Inst) -> &[Operand] {
        &self.insts[insn.index()].operands
    }
    fn inst_clobbers(&self, _insn: Inst) -> PRegSet {
        PRegSet::empty()
    }
    fn num_vregs(&self) -> usize {
        self.num_vregs
    }
    fn spillslot_size(&self, _regclass: RegClass) -> usize {
        1
    }
    fn control_phi_regions(&self) -> &[ControlPhiRegion] {
        &self.regions
    }
}

fn env(num_int_regs: usize) -> MachineEnv {
    let mut preferred = PRegSet::empty();
    let mut non_preferred = PRegSet::empty();
    let half = (num_int_regs / 2).max(1);
    for i in 0..num_int_regs {
        let preg = PReg::new(i, RegClass::Int);
        if i < half {
            preferred = preferred.with(preg);
        } else {
            non_preferred = non_preferred.with(preg);
        }
    }
    MachineEnv {
        preferred_regs_by_class: [preferred, PRegSet::empty(), PRegSet::empty()],
        non_preferred_regs_by_class: [non_preferred, PRegSet::empty(), PRegSet::empty()],
        scratch_by_class: [None, None, None],
        fixed_stack_slots: vec![],
    }
}

fn run_and_check(
    f: &TestFunc,
    env: &MachineEnv,
    mode: ControlPhiMode,
) -> Result<Output, RegAllocError> {
    let opts = RegallocOptions {
        verbose_log: false,
        validate_ssa: true,
        algorithm: Algorithm::Ion,
        control_phi_mode: mode,
    };
    let out = crate::run(f, env, &opts)?;
    let mut checker = Checker::new_with_mode(f, env, mode);
    checker.prepare(&out);
    checker
        .run()
        .unwrap_or_else(|e| panic!("checker failed in mode {:?}: {:?}", mode, e));
    Ok(out)
}

const BOTH_MODES: [ControlPhiMode; 2] = [ControlPhiMode::Packed, ControlPhiMode::Ambient];

/// Outcome of one real allocation attempt, stopped at the end of
/// liveness: what `Env::init` returned, the demotion set a safety net
/// produced from the **final** (pass-B) liveness, and the foreign-arm
/// net's own verdict on that same liveness.
///
/// The last field is what lets a test attribute a demotion to one net
/// or the other: the foreign-arm net runs first, so a non-empty
/// demotion set alongside an empty `foreign_arm` verdict can only have
/// come from the entry-leak net.
struct InitAttempt {
    result: Result<(), RegAllocError>,
    demotions: Vec<(u32, u32)>,
    foreign_arm: Vec<(u32, u32)>,
}

/// Run the real pipeline (CFG analysis, pass-A classification, pass-B
/// liveness, live-range construction) for a single attempt, with no
/// roles pre-demoted. Unlike feeding the nets a hand-built live-in
/// set, this exercises them exactly as `ion::run` does.
fn init_once(f: &TestFunc, menv: &MachineEnv, mode: ControlPhiMode) -> InitAttempt {
    let mut ctx = Ctx::default();
    ctx.cfginfo.init(f, &mut ctx.cfginfo_ctx).unwrap();
    ctx.control_phi = ControlPhiAnalysis::compute(f, mode, &FxHashSet::default()).unwrap();
    let mut env = Env::new(f, menv, &mut ctx);
    let result = env.init();
    let foreign_arm = env.ctx.control_phi.foreign_arm_demotions(&env.ctx.liveins);
    let demotions = env.ctx.control_phi_demotions.clone();
    InitAttempt {
        result,
        demotions,
        foreign_arm,
    }
}

// ---------------------------------------------------------------
// Shapes.
// ---------------------------------------------------------------

struct BasicShape {
    f: TestFunc,
    /// (payload vreg, def inst, use inst) for callsite A.
    p1: (VReg, Inst, Inst),
    /// Same for callsite B.
    q1: (VReg, Inst, Inst),
}

/// The report-003 shape: two callsites with one payload each, a
/// two-block shared body with a carrier param and an internal temp,
/// per-label arms consuming the body result and the caller-local
/// payload, then a merge.
///
/// ```text
/// b0:  def c; branch -> b1, b2
/// b1:  def ka; def p1; branch -> b3(ka)          (callsite A, label 0)
/// b2:  def kb; def q1; branch -> b3(kb)          (callsite B, label 1)
/// b3:  param k; def t (use k); branch -> b4      (body entry)
/// b4:  def r (use t); branch -> b5(r), b6(r)     (dispatch)
/// b5:  param ra; def x (use ra, p1); branch -> b7(x)   (arm A)
/// b6:  param rb; def y (use rb, q1); branch -> b7(y)   (arm B)
/// b7:  param m; ret (use m)
/// ```
fn basic_shape() -> BasicShape {
    let mut b = TestFunc::builder();
    let b0 = b.block();
    let b1 = b.block();
    let b2 = b.block();
    let b3 = b.block();
    let b4 = b.block();
    let b5 = b.block();
    let b6 = b.block();
    let b7 = b.block();

    let c = b.vreg(RegClass::Int);
    let ka = b.vreg(RegClass::Int);
    let kb = b.vreg(RegClass::Int);
    let p1 = b.vreg(RegClass::Int);
    let q1 = b.vreg(RegClass::Int);
    let k = b.vreg(RegClass::Int);
    let t = b.vreg(RegClass::Int);
    let r = b.vreg(RegClass::Int);
    let ra = b.vreg(RegClass::Int);
    let rb = b.vreg(RegClass::Int);
    let x = b.vreg(RegClass::Int);
    let y = b.vreg(RegClass::Int);
    let m = b.vreg(RegClass::Int);

    b.inst(b0, &[Operand::reg_def(c)]);
    b.branch(b0);
    b.edge(b0, b1, &[]);
    b.edge(b0, b2, &[]);

    b.inst(b1, &[Operand::reg_def(ka)]);
    let p1_def = Inst::new(3);
    b.inst(b1, &[Operand::reg_def(p1)]);
    b.branch(b1);
    b.edge(b1, b3, &[ka]);

    b.inst(b2, &[Operand::reg_def(kb)]);
    let q1_def = Inst::new(6);
    b.inst(b2, &[Operand::reg_def(q1)]);
    b.branch(b2);
    b.edge(b2, b3, &[kb]);

    b.params(b3, &[k]);
    b.inst(b3, &[Operand::reg_def(t), Operand::reg_use(k)]);
    b.branch(b3);
    b.edge(b3, b4, &[]);

    b.inst(b4, &[Operand::reg_def(r), Operand::reg_use(t)]);
    b.branch(b4);
    b.edge(b4, b5, &[r]);
    b.edge(b4, b6, &[r]);

    b.params(b5, &[ra]);
    let p1_use = Inst::new(12);
    b.inst(
        b5,
        &[
            Operand::reg_def(x),
            Operand::reg_use(ra),
            Operand::reg_use(p1),
        ],
    );
    b.branch(b5);
    b.edge(b5, b7, &[x]);

    b.params(b6, &[rb]);
    let q1_use = Inst::new(14);
    b.inst(
        b6,
        &[
            Operand::reg_def(y),
            Operand::reg_use(rb),
            Operand::reg_use(q1),
        ],
    );
    b.branch(b6);
    b.edge(b6, b7, &[y]);

    b.params(b7, &[m]);
    b.ret(b7, &[Operand::reg_use(m)]);

    b.region(b3, b4, &[b3, b4], &[(b1, 0), (b2, 1)], &[(0, b5), (1, b6)]);

    BasicShape {
        f: b.finish(),
        p1: (p1, p1_def, p1_use),
        q1: (q1, q1_def, q1_use),
    }
}

// ---------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------

#[test]
fn basic_shape_allocates_in_both_modes() {
    for mode in BOTH_MODES {
        let shape = basic_shape();
        run_and_check(&shape.f, &env(8), mode).unwrap();
    }
}

#[test]
fn basic_shape_sanity_check_inst_numbering() {
    let shape = basic_shape();
    let f = &shape.f;
    // The hard-coded Inst indices in `basic_shape` must point at the
    // defining/using instructions of the payloads.
    for &(v, def, use_) in &[shape.p1, shape.q1] {
        let dops = f.inst_operands(def);
        assert!(
            dops.iter().any(|o| o.vreg() == v),
            "bad def index for {}",
            v
        );
        let uops = f.inst_operands(use_);
        assert!(
            uops.iter().any(|o| o.vreg() == v),
            "bad use index for {}",
            v
        );
    }
}

/// Exercise the proactive demotion boundary with an adversarial final
/// liveness result. Pass A classifies `p1` as label 0's payload; if a
/// later/final liveness computation finds it live at label 1's arm,
/// the role must be demoted and published for the checker.
#[test]
fn foreign_arm_safety_net_detects_and_publishes_demotion() {
    for mode in BOTH_MODES {
        let shape = basic_shape();
        let analysis = ControlPhiAnalysis::compute(&shape.f, mode, &FxHashSet::default()).unwrap();
        let p1 = shape.p1.0;
        let payload = analysis.payload_in_region(p1.vreg(), 0).unwrap();
        let foreign_arm = analysis.regions[0]
            .arm_of_label
            .iter()
            .find_map(|(&label, &arm)| (label != payload.label).then_some(arm))
            .unwrap();

        let mut final_liveins: Vec<IndexSet> =
            (0..shape.f.num_blocks()).map(|_| IndexSet::new()).collect();
        final_liveins[foreign_arm.index()].set(p1.vreg(), true);

        let detected = analysis.foreign_arm_demotions(&final_liveins);
        assert_eq!(detected, vec![(0, p1.vreg() as u32)]);

        let mut out = Output::default();
        publish_control_phi_demotions(&mut out, detected.into_iter().collect());
        assert_eq!(out.control_phi_demotions, vec![(0, p1.vreg() as u32)]);
        assert!(!out.control_phi_demotions.is_empty());
    }
}

/// Exercise the reactive entry-leak boundary. Any payload value that
/// reaches the function entry loses all of its region roles before
/// retry, and the complete set is published for checker preparation.
#[test]
fn entry_leak_safety_net_detects_and_publishes_demotions() {
    for mode in BOTH_MODES {
        let shape = basic_shape();
        let analysis = ControlPhiAnalysis::compute(&shape.f, mode, &FxHashSet::default()).unwrap();
        let payloads = [shape.p1.0, shape.q1.0];
        let mut entry_liveins = IndexSet::new();
        for payload in payloads {
            entry_liveins.set(payload.vreg(), true);
        }

        let detected = analysis.entry_leak_demotions(&entry_liveins);
        let expected = payloads
            .iter()
            .map(|v| (0, v.vreg() as u32))
            .collect::<Vec<_>>();
        assert_eq!(detected, expected);

        let mut out = Output::default();
        publish_control_phi_demotions(&mut out, detected.into_iter().collect());
        assert_eq!(out.control_phi_demotions, expected);
        assert!(!out.control_phi_demotions.is_empty());
    }
}

/// Two sibling regions, `A` rotated into `B`, arranged so that pass A
/// genuinely misclassifies a value and only the *final* liveness can
/// see it. This drives the foreign-arm net through the real allocator
/// pipeline rather than through an injected live-in set.
///
/// ```text
/// b0:   def v; -> ca0, ca1, cb2
/// ca0:  -> ea            (A callsite, label 0)
/// ca1:  -> ea            (A callsite, label 1)
/// ea:   body entry       (A body)
/// da:   dispatch -> aa0, aa1
/// aa0:  use v; -> cb1    (A arm, label 0)
/// aa1:  -> cb0           (A arm, label 1)
/// cb0/cb1/cb2: -> eb     (B callsites, labels 0/1/2)
/// eb:   body entry       (B body)
/// db:   dispatch -> ab0, ab1
/// ab0:  -> ret           (B arm, label 0)
/// ab1:  use v; -> ret    (B arm, labels 1 *and* 2)
/// ```
///
/// Pass A walks the augmented graph, where an arm is reachable only
/// from its own label's callsites and a dispatch reaches no arm at
/// all. From `aa1` it can therefore reach `cb0`, `eb`, `db` — but
/// never `ab1`, so it never sees the second use of `v` and concludes
/// that `v` lives exactly across `ca0 → aa0`: a payload of `(A, 0)`.
///
/// That is wrong. `B` is entered from `A`'s *label-1* arm and `v` is
/// used past `B`'s exit, so `v` is realizably live through `A`'s body
/// under label 1 as well. `v` escapes `B`'s own payload treatment
/// because `B`'s labels 1 and 2 share an arm block, which disables
/// payload classification there — so neither packed mode's synthetic
/// transfers nor ambient mode's entry-edge filter cut it, and the flat
/// pass-B liveness carries `v` back into `aa1`, `A`'s foreign arm.
///
/// Treating `v` as a payload would leave it undefined on the label-1
/// path (packed: it is only delivered at `aa0`; ambient: the
/// entry-edge filter cuts a range that is genuinely needed — the
/// silent hole). The net must demote it, publish the demotion, and the
/// retry must then allocate a checker-clean result.
#[test]
fn foreign_arm_net_demotes_pass_a_misclassification_end_to_end() {
    for mode in BOTH_MODES {
        let mut b = TestFunc::builder();
        let b0 = b.block();
        let ca0 = b.block();
        let ca1 = b.block();
        let ea = b.block();
        let da = b.block();
        let aa0 = b.block();
        let aa1 = b.block();
        let cb0 = b.block();
        let cb1 = b.block();
        let cb2 = b.block();
        let eb = b.block();
        let db = b.block();
        let ab0 = b.block();
        let ab1 = b.block();
        let ret = b.block();

        let v = b.vreg(RegClass::Int);
        let ka0 = b.vreg(RegClass::Int);
        let ka1 = b.vreg(RegClass::Int);
        let ka = b.vreg(RegClass::Int);
        let ta = b.vreg(RegClass::Int);
        let ra = b.vreg(RegClass::Int);
        let pa0 = b.vreg(RegClass::Int);
        let pa1 = b.vreg(RegClass::Int);
        let x = b.vreg(RegClass::Int);
        let y = b.vreg(RegClass::Int);
        let kb0 = b.vreg(RegClass::Int);
        let kb1 = b.vreg(RegClass::Int);
        let kb2 = b.vreg(RegClass::Int);
        let kb = b.vreg(RegClass::Int);
        let tb = b.vreg(RegClass::Int);
        let rb = b.vreg(RegClass::Int);
        let qb0 = b.vreg(RegClass::Int);
        let qb1 = b.vreg(RegClass::Int);
        let w = b.vreg(RegClass::Int);
        let m = b.vreg(RegClass::Int);

        b.inst(b0, &[Operand::reg_def(v)]);
        b.branch(b0);
        b.edge(b0, ca0, &[]);
        b.edge(b0, ca1, &[]);
        b.edge(b0, cb2, &[]);

        b.inst(ca0, &[Operand::reg_def(ka0)]);
        b.branch(ca0);
        b.edge(ca0, ea, &[ka0]);

        b.inst(ca1, &[Operand::reg_def(ka1)]);
        b.branch(ca1);
        b.edge(ca1, ea, &[ka1]);

        b.params(ea, &[ka]);
        b.inst(ea, &[Operand::reg_def(ta), Operand::reg_use(ka)]);
        b.branch(ea);
        b.edge(ea, da, &[]);

        b.inst(da, &[Operand::reg_def(ra), Operand::reg_use(ta)]);
        b.branch(da);
        b.edge(da, aa0, &[ra]);
        b.edge(da, aa1, &[ra]);

        // Region A, label 0: the (mis)classified payload use.
        b.params(aa0, &[pa0]);
        b.inst(
            aa0,
            &[
                Operand::reg_def(x),
                Operand::reg_use(pa0),
                Operand::reg_use(v),
            ],
        );
        b.branch(aa0);
        b.edge(aa0, cb1, &[]);

        // Region A, label 1: rotates into region B.
        b.params(aa1, &[pa1]);
        b.inst(aa1, &[Operand::reg_def(y), Operand::reg_use(pa1)]);
        b.branch(aa1);
        b.edge(aa1, cb0, &[]);

        b.inst(cb0, &[Operand::reg_def(kb0), Operand::reg_use(y)]);
        b.branch(cb0);
        b.edge(cb0, eb, &[kb0]);

        b.inst(cb1, &[Operand::reg_def(kb1), Operand::reg_use(x)]);
        b.branch(cb1);
        b.edge(cb1, eb, &[kb1]);

        b.inst(cb2, &[Operand::reg_def(kb2)]);
        b.branch(cb2);
        b.edge(cb2, eb, &[kb2]);

        b.params(eb, &[kb]);
        b.inst(eb, &[Operand::reg_def(tb), Operand::reg_use(kb)]);
        b.branch(eb);
        b.edge(eb, db, &[]);

        b.inst(db, &[Operand::reg_def(rb), Operand::reg_use(tb)]);
        b.branch(db);
        b.edge(db, ab0, &[rb]);
        b.edge(db, ab1, &[rb]);

        b.params(ab0, &[qb0]);
        b.branch(ab0);
        b.edge(ab0, ret, &[qb0]);

        // Region B, labels 1 and 2 share this arm, so payload
        // classification is disabled here and `v` stays ordinary.
        b.params(ab1, &[qb1]);
        b.inst(
            ab1,
            &[
                Operand::reg_def(w),
                Operand::reg_use(qb1),
                Operand::reg_use(v),
            ],
        );
        b.branch(ab1);
        b.edge(ab1, ret, &[w]);

        b.params(ret, &[m]);
        b.ret(ret, &[Operand::reg_use(m)]);

        b.region(
            ea,
            da,
            &[ea, da],
            &[(ca0, 0), (ca1, 1)],
            &[(0, aa0), (1, aa1)],
        );
        b.region(
            eb,
            db,
            &[eb, db],
            &[(cb0, 0), (cb1, 1), (cb2, 2)],
            &[(0, ab0), (1, ab1), (2, ab1)],
        );
        let f = b.finish();

        // Pass A must actually make the mistake, otherwise the net is
        // not what this test is exercising.
        let analysis = ControlPhiAnalysis::compute(&f, mode, &FxHashSet::default()).unwrap();
        let payload = analysis
            .payload_in_region(v.vreg(), 0)
            .unwrap_or_else(|| panic!("pass A did not classify v as a payload in mode {:?}", mode));
        assert_eq!(payload.label, 0);

        // The real pass-B liveness must trip the *foreign-arm* net.
        let attempt = init_once(&f, &env(8), mode);
        assert!(
            matches!(attempt.result, Err(RegAllocError::ControlPhi(_))),
            "expected a demotion request in mode {:?}, got {:?}",
            mode,
            attempt.result
        );
        assert_eq!(
            attempt.foreign_arm,
            vec![(0, v.vreg() as u32)],
            "the foreign-arm net did not fire in mode {:?}",
            mode
        );
        assert_eq!(attempt.demotions, attempt.foreign_arm);

        // End-to-end: the retry then succeeds, the demotion is
        // published for the checker, and the checker validates it.
        let out = run_and_check(&f, &env(8), mode).unwrap();
        assert_eq!(
            out.control_phi_demotions,
            vec![(0, v.vreg() as u32)],
            "foreign-arm demotion not published in mode {:?}",
            mode
        );
        assert!(!out.control_phi_demotions.is_empty());
    }
}

#[test]
fn packed_mode_coalesces_payloads() {
    let shape = basic_shape();
    let out = run_and_check(&shape.f, &env(8), ControlPhiMode::Packed).unwrap();

    // The payload must stay in one location from its def (in the
    // callsite) to its use (in the arm): the payload bundle and the
    // carrier π bundle merge, so no move is needed at either edge.
    let alloc_at = |inst: Inst, v: VReg| {
        let ops = shape.f.inst_operands(inst);
        let idx = ops.iter().position(|o| o.vreg() == v).unwrap();
        out.inst_allocs(inst)[idx]
    };
    let (p1, p1_def, p1_use) = shape.p1;
    let (q1, q1_def, q1_use) = shape.q1;
    assert_eq!(
        alloc_at(p1_def, p1),
        alloc_at(p1_use, p1),
        "payload A moved between callsite and arm"
    );
    assert_eq!(
        alloc_at(q1_def, q1),
        alloc_at(q1_use, q1),
        "payload B moved between callsite and arm"
    );
    // And the two payloads share the carrier's location: body
    // pressure is max, not sum.
    assert_eq!(
        alloc_at(p1_def, p1),
        alloc_at(q1_def, q1),
        "payloads of different labels should share the carrier slot"
    );
}

#[test]
fn checker_catches_tampered_allocation() {
    let shape = basic_shape();
    let mut out = run_and_check(&shape.f, &env(8), ControlPhiMode::Packed).unwrap();

    // Tamper: point the payload use at a different (wrong) register.
    let (p1, _, p1_use) = shape.p1;
    let ops = shape.f.inst_operands(p1_use);
    let idx = ops.iter().position(|o| o.vreg() == p1).unwrap();
    let old = out.inst_allocs(p1_use)[idx];
    let wrong = crate::Allocation::reg(PReg::new(7, RegClass::Int));
    assert_ne!(old, wrong, "test needs a distinct wrong register");
    let base = out.inst_alloc_offsets[p1_use.index()] as usize;
    out.allocs[base + idx] = wrong;

    let menv = env(8);
    let mut checker = Checker::new_with_mode(&shape.f, &menv, ControlPhiMode::Packed);
    checker.prepare(&out);
    assert!(
        checker.run().is_err(),
        "checker must reject a tampered payload allocation"
    );
}

/// Callsite A passes two payloads, callsite B passes none: slot 1 is
/// undef-padded on the B entry edge.
#[test]
fn asymmetric_payload_counts_pad_with_undef() {
    for mode in BOTH_MODES {
        let mut b = TestFunc::builder();
        let b0 = b.block();
        let b1 = b.block();
        let b2 = b.block();
        let b3 = b.block(); // body (entry == dispatch)
        let b5 = b.block();
        let b6 = b.block();
        let b7 = b.block();

        let c = b.vreg(RegClass::Int);
        let ka = b.vreg(RegClass::Int);
        let kb = b.vreg(RegClass::Int);
        let p1 = b.vreg(RegClass::Int);
        let p2 = b.vreg(RegClass::Int);
        let k = b.vreg(RegClass::Int);
        let x = b.vreg(RegClass::Int);
        let y = b.vreg(RegClass::Int);
        let m = b.vreg(RegClass::Int);

        b.inst(b0, &[Operand::reg_def(c)]);
        b.branch(b0);
        b.edge(b0, b1, &[]);
        b.edge(b0, b2, &[]);

        b.inst(b1, &[Operand::reg_def(ka)]);
        b.inst(b1, &[Operand::reg_def(p1)]);
        b.inst(b1, &[Operand::reg_def(p2)]);
        b.branch(b1);
        b.edge(b1, b3, &[ka]);

        b.inst(b2, &[Operand::reg_def(kb)]);
        b.branch(b2);
        b.edge(b2, b3, &[kb]);

        // Single-block body: entry == dispatch.
        b.params(b3, &[k]);
        b.branch(b3);
        b.edge(b3, b5, &[k]);
        b.edge(b3, b6, &[k]);

        let ra = b.vreg(RegClass::Int);
        b.params(b5, &[ra]);
        b.inst(
            b5,
            &[
                Operand::reg_def(x),
                Operand::reg_use(ra),
                Operand::reg_use(p1),
                Operand::reg_use(p2),
            ],
        );
        b.branch(b5);
        b.edge(b5, b7, &[x]);

        let rb = b.vreg(RegClass::Int);
        b.params(b6, &[rb]);
        b.inst(b6, &[Operand::reg_def(y), Operand::reg_use(rb)]);
        b.branch(b6);
        b.edge(b6, b7, &[y]);

        b.params(b7, &[m]);
        b.ret(b7, &[Operand::reg_use(m)]);

        b.region(b3, b3, &[b3], &[(b1, 0), (b2, 1)], &[(0, b5), (1, b6)]);

        let f = b.finish();
        run_and_check(&f, &env(8), mode).unwrap();
    }
}

/// More payloads per callsite than there are registers: forces π (and
/// payload) spills through the body.
#[test]
fn payload_pressure_spills_correctly() {
    for mode in BOTH_MODES {
        let mut b = TestFunc::builder();
        let b0 = b.block();
        let b1 = b.block();
        let b2 = b.block();
        let b3 = b.block();
        let b5 = b.block();
        let b6 = b.block();
        let b7 = b.block();

        let c = b.vreg(RegClass::Int);
        let ka = b.vreg(RegClass::Int);
        let kb = b.vreg(RegClass::Int);
        let k = b.vreg(RegClass::Int);
        let m = b.vreg(RegClass::Int);

        const N: usize = 6;
        let ps: Vec<VReg> = (0..N).map(|_| b.vreg(RegClass::Int)).collect();
        let qs: Vec<VReg> = (0..N).map(|_| b.vreg(RegClass::Int)).collect();

        b.inst(b0, &[Operand::reg_def(c)]);
        b.branch(b0);
        b.edge(b0, b1, &[]);
        b.edge(b0, b2, &[]);

        b.inst(b1, &[Operand::reg_def(ka)]);
        for &p in &ps {
            b.inst(b1, &[Operand::reg_def(p)]);
        }
        b.branch(b1);
        b.edge(b1, b3, &[ka]);

        b.inst(b2, &[Operand::reg_def(kb)]);
        for &q in &qs {
            b.inst(b2, &[Operand::reg_def(q)]);
        }
        b.branch(b2);
        b.edge(b2, b3, &[kb]);

        b.params(b3, &[k]);
        // Body-internal pressure: a few temps live at once.
        let t0 = b.vreg(RegClass::Int);
        let t1 = b.vreg(RegClass::Int);
        b.inst(b3, &[Operand::reg_def(t0), Operand::reg_use(k)]);
        b.inst(b3, &[Operand::reg_def(t1), Operand::reg_use(t0)]);
        b.branch(b3);
        b.edge(b3, b5, &[t1]);
        b.edge(b3, b6, &[t1]);

        // Consume the payloads over a chain of instructions so no
        // single instruction needs more registers than exist; the
        // pressure still forces spills across the body.
        let ra = b.vreg(RegClass::Int);
        b.params(b5, &[ra]);
        let mut acc = ra;
        for &p in &ps {
            let next = b.vreg(RegClass::Int);
            b.inst(
                b5,
                &[
                    Operand::reg_def(next),
                    Operand::reg_use(acc),
                    Operand::reg_use(p),
                ],
            );
            acc = next;
        }
        let x = acc;
        b.branch(b5);
        b.edge(b5, b7, &[x]);

        let rb = b.vreg(RegClass::Int);
        b.params(b6, &[rb]);
        let mut acc = rb;
        for &q in &qs {
            let next = b.vreg(RegClass::Int);
            b.inst(
                b6,
                &[
                    Operand::reg_def(next),
                    Operand::reg_use(acc),
                    Operand::reg_use(q),
                ],
            );
            acc = next;
        }
        let y = acc;
        b.branch(b6);
        b.edge(b6, b7, &[y]);

        b.params(b7, &[m]);
        b.ret(b7, &[Operand::reg_use(m)]);

        b.region(b3, b3, &[b3], &[(b1, 0), (b2, 1)], &[(0, b5), (1, b6)]);

        let f = b.finish();
        // Only 4 registers for 6 payloads per side (plus temps).
        run_and_check(&f, &env(4), mode).unwrap();
    }
}

/// A value defined above both callsites and used in both arms is
/// context-universal: ordinary flat SSA, kept live through the body.
#[test]
fn context_universal_value_flows_flat() {
    for mode in BOTH_MODES {
        let mut b = TestFunc::builder();
        let b0 = b.block();
        let b1 = b.block();
        let b2 = b.block();
        let b3 = b.block();
        let b5 = b.block();
        let b6 = b.block();
        let b7 = b.block();

        let u = b.vreg(RegClass::Int);
        let ka = b.vreg(RegClass::Int);
        let kb = b.vreg(RegClass::Int);
        let k = b.vreg(RegClass::Int);
        let x = b.vreg(RegClass::Int);
        let y = b.vreg(RegClass::Int);
        let m = b.vreg(RegClass::Int);

        b.inst(b0, &[Operand::reg_def(u)]);
        b.branch(b0);
        b.edge(b0, b1, &[]);
        b.edge(b0, b2, &[]);

        b.inst(b1, &[Operand::reg_def(ka)]);
        b.branch(b1);
        b.edge(b1, b3, &[ka]);

        b.inst(b2, &[Operand::reg_def(kb)]);
        b.branch(b2);
        b.edge(b2, b3, &[kb]);

        b.params(b3, &[k]);
        b.branch(b3);
        b.edge(b3, b5, &[]);
        b.edge(b3, b6, &[]);

        b.inst(b5, &[Operand::reg_def(x), Operand::reg_use(u)]);
        b.branch(b5);
        b.edge(b5, b7, &[x]);

        b.inst(b6, &[Operand::reg_def(y), Operand::reg_use(u)]);
        b.branch(b6);
        b.edge(b6, b7, &[y]);

        b.params(b7, &[m]);
        b.ret(b7, &[Operand::reg_use(m), Operand::reg_use(u)]);

        b.region(b3, b3, &[b3], &[(b1, 0), (b2, 1)], &[(0, b5), (1, b6)]);

        let f = b.finish();
        run_and_check(&f, &env(8), mode).unwrap();
    }
}

/// A loop that traverses the region twice under different labels:
/// b0 → cs_a → body → arm_a → latch → cs_b → body → arm_b → ret,
/// with the latch also able to exit.
#[test]
fn loop_through_region() {
    for mode in BOTH_MODES {
        let mut b = TestFunc::builder();
        let b0 = b.block();
        let b1 = b.block(); // cs_a
        let b2 = b.block(); // cs_b
        let b3 = b.block(); // body
        let b5 = b.block(); // arm_a
        let b6 = b.block(); // arm_b
        let b8 = b.block(); // latch after arm_a
        let b10 = b.block(); // exit stub from latch
        let b9 = b.block(); // ret

        let ka = b.vreg(RegClass::Int);
        let kb = b.vreg(RegClass::Int);
        let k = b.vreg(RegClass::Int);
        let p1 = b.vreg(RegClass::Int);
        let q1 = b.vreg(RegClass::Int);
        let x = b.vreg(RegClass::Int);
        let y = b.vreg(RegClass::Int);
        let m = b.vreg(RegClass::Int);

        b.branch(b0);
        b.edge(b0, b1, &[]);

        b.inst(b1, &[Operand::reg_def(ka)]);
        b.inst(b1, &[Operand::reg_def(p1)]);
        b.branch(b1);
        b.edge(b1, b3, &[ka]);

        b.inst(b2, &[Operand::reg_def(kb)]);
        b.inst(b2, &[Operand::reg_def(q1)]);
        b.branch(b2);
        b.edge(b2, b3, &[kb]);

        b.params(b3, &[k]);
        b.branch(b3);
        b.edge(b3, b5, &[k]);
        b.edge(b3, b6, &[k]);

        let ra = b.vreg(RegClass::Int);
        b.params(b5, &[ra]);
        b.inst(
            b5,
            &[
                Operand::reg_def(x),
                Operand::reg_use(ra),
                Operand::reg_use(p1),
            ],
        );
        b.branch(b5);
        b.edge(b5, b8, &[]);

        b.inst(b8, &[]);
        b.branch(b8);
        b.edge(b8, b2, &[]);
        b.edge(b8, b10, &[]);

        b.branch(b10);
        b.edge(b10, b9, &[x]);

        let rb = b.vreg(RegClass::Int);
        b.params(b6, &[rb]);
        b.inst(
            b6,
            &[
                Operand::reg_def(y),
                Operand::reg_use(rb),
                Operand::reg_use(q1),
            ],
        );
        b.branch(b6);
        b.edge(b6, b9, &[y]);

        b.params(b9, &[m]);
        b.ret(b9, &[Operand::reg_use(m)]);

        b.region(b3, b3, &[b3], &[(b1, 0), (b2, 1)], &[(0, b5), (1, b6)]);

        let f = b.finish();
        run_and_check(&f, &env(8), mode).unwrap();
    }
}

/// Two callsites share one label (they resume at the same arm): a
/// payload for that label must be live from both callsites, so its
/// def sits above the branch that separates them.
#[test]
fn shared_label_two_callsites() {
    for mode in BOTH_MODES {
        let mut b = TestFunc::builder();
        let b0 = b.block();
        let b1 = b.block(); // cs_a1 (label 0)
        let b2 = b.block(); // cs_a2 (label 0)
        let b8 = b.block(); // cs_b (label 1)
        let b3 = b.block(); // body
        let b5 = b.block(); // arm 0
        let b6 = b.block(); // arm 1
        let b7 = b.block(); // ret

        let p1 = b.vreg(RegClass::Int); // payload for label 0, def in b0
        let ka = b.vreg(RegClass::Int);
        let kb = b.vreg(RegClass::Int);
        let kc = b.vreg(RegClass::Int);
        let k = b.vreg(RegClass::Int);
        let m = b.vreg(RegClass::Int);

        b.inst(b0, &[Operand::reg_def(p1)]);
        b.branch(b0);
        b.edge(b0, b1, &[]);
        b.edge(b0, b2, &[]);
        b.edge(b0, b8, &[]);

        b.inst(b1, &[Operand::reg_def(ka)]);
        b.branch(b1);
        b.edge(b1, b3, &[ka]);

        b.inst(b2, &[Operand::reg_def(kb)]);
        b.branch(b2);
        b.edge(b2, b3, &[kb]);

        b.inst(b8, &[Operand::reg_def(kc)]);
        b.branch(b8);
        b.edge(b8, b3, &[kc]);

        b.params(b3, &[k]);
        b.branch(b3);
        b.edge(b3, b5, &[]);
        b.edge(b3, b6, &[]);

        let x = b.vreg(RegClass::Int);
        b.inst(b5, &[Operand::reg_def(x), Operand::reg_use(p1)]);
        b.branch(b5);
        b.edge(b5, b7, &[x]);

        let y = b.vreg(RegClass::Int);
        b.inst(b6, &[Operand::reg_def(y)]);
        b.branch(b6);
        b.edge(b6, b7, &[y]);

        b.params(b7, &[m]);
        b.ret(b7, &[Operand::reg_use(m)]);

        b.region(
            b3,
            b3,
            &[b3],
            &[(b1, 0), (b2, 0), (b8, 1)],
            &[(0, b5), (1, b6)],
        );

        let f = b.finish();
        run_and_check(&f, &env(8), mode).unwrap();
    }
}

/// A vreg that is a *real blockparam of one arm* and simultaneously a
/// *payload of the sibling label* (the ref-test shape): the loop
/// enters via label 1, the arm's param defines the value, the loop
/// re-enters via label 0 carrying it as a payload, and the label-0
/// arm consumes it. The real blockparam transfer (dispatch→arm1) and
/// the synthetic payload transfer (dispatch→arm0) share
/// `(from_block, to_vreg)` and must not collide in the half-move
/// source map.
#[test]
fn arm_param_is_sibling_label_payload() {
    for mode in BOTH_MODES {
        let mut b = TestFunc::builder();
        let b0 = b.block();
        let b2 = b.block(); // cs label 1
        let b3 = b.block(); // body: entry == dispatch
        let b6 = b.block(); // arm label 1
        let b8 = b.block(); // loop latch
        let b1 = b.block(); // cs label 0
        let b5 = b.block(); // arm label 0
        let b9 = b.block(); // exit without payload use

        let k2 = b.vreg(RegClass::Int);
        let k1 = b.vreg(RegClass::Int);
        let k = b.vreg(RegClass::Int);
        let t = b.vreg(RegClass::Int);
        let vp = b.vreg(RegClass::Int); // arm-1 param and label-0 payload
        let c8 = b.vreg(RegClass::Int);
        let x = b.vreg(RegClass::Int);

        b.branch(b0);
        b.edge(b0, b2, &[]);

        b.inst(b2, &[Operand::reg_def(k2)]);
        b.branch(b2);
        b.edge(b2, b3, &[k2]);

        b.params(b3, &[k]);
        b.inst(b3, &[Operand::reg_def(t), Operand::reg_use(k)]);
        b.branch(b3);
        b.edge(b3, b5, &[]);
        b.edge(b3, b6, &[t]);

        b.params(b6, &[vp]);
        b.branch(b6);
        b.edge(b6, b8, &[]);

        b.inst(b8, &[Operand::reg_def(c8)]);
        b.branch(b8);
        b.edge(b8, b1, &[]);
        b.edge(b8, b9, &[]);

        b.inst(b1, &[Operand::reg_def(k1)]);
        b.branch(b1);
        b.edge(b1, b3, &[k1]);

        b.inst(b5, &[Operand::reg_def(x), Operand::reg_use(vp)]);
        b.ret(b5, &[Operand::reg_use(x)]);

        b.ret(b9, &[Operand::reg_use(c8)]);

        b.region(b3, b3, &[b3], &[(b1, 0), (b2, 1)], &[(0, b5), (1, b6)]);

        let f = b.finish();
        run_and_check(&f, &env(6), mode).unwrap();
    }
}

/// A payload of region A whose use lies *inside* region B's body
/// (chained regions; the SpiderMonkey shape): the use is legal —
/// every realizable path into B's body, under both of B's labels,
/// passed A's label-1 callsite — and liveness routes it as a payload
/// of A and a context-universal value of B.
#[test]
fn payload_used_inside_downstream_body() {
    for mode in BOTH_MODES {
        let mut b = TestFunc::builder();
        let b0 = b.block();
        let b1 = b.block(); // cs A label 0
        let b2 = b.block(); // cs A label 1, defines the payload
        let b3 = b.block(); // body A (entry == dispatch)
        let b5 = b.block(); // arm A0: exits without the payload
        let b6 = b.block(); // arm A1: continues into region B
        let b7 = b.block(); // cs B label 0
        let b8 = b.block(); // cs B label 1
        let b9 = b.block(); // body B (entry == dispatch): uses the payload
        let b10 = b.block(); // arm B0
        let b11 = b.block(); // arm B1

        let ka = b.vreg(RegClass::Int);
        let kb = b.vreg(RegClass::Int);
        let p = b.vreg(RegClass::Int);
        let k = b.vreg(RegClass::Int);
        let kc = b.vreg(RegClass::Int);
        let kd = b.vreg(RegClass::Int);
        let k2 = b.vreg(RegClass::Int);
        let t = b.vreg(RegClass::Int);
        let x = b.vreg(RegClass::Int);
        let y = b.vreg(RegClass::Int);

        b.branch(b0);
        b.edge(b0, b1, &[]);
        b.edge(b0, b2, &[]);

        b.inst(b1, &[Operand::reg_def(ka)]);
        b.branch(b1);
        b.edge(b1, b3, &[ka]);

        b.inst(b2, &[Operand::reg_def(kb)]);
        b.inst(b2, &[Operand::reg_def(p)]);
        b.branch(b2);
        b.edge(b2, b3, &[kb]);

        b.params(b3, &[k]);
        b.branch(b3);
        b.edge(b3, b5, &[]);
        b.edge(b3, b6, &[]);

        b.ret(b5, &[]);

        b.branch(b6);
        b.edge(b6, b7, &[]);
        b.edge(b6, b8, &[]);

        b.inst(b7, &[Operand::reg_def(kc)]);
        b.branch(b7);
        b.edge(b7, b9, &[kc]);

        b.inst(b8, &[Operand::reg_def(kd)]);
        b.branch(b8);
        b.edge(b8, b9, &[kd]);

        b.params(b9, &[k2]);
        // The payload use inside B's body: legal because every
        // realizable path here (under either of B's labels) came
        // through A's label-1 callsite.
        b.inst(
            b9,
            &[
                Operand::reg_def(t),
                Operand::reg_use(k2),
                Operand::reg_use(p),
            ],
        );
        b.branch(b9);
        b.edge(b9, b10, &[t]);
        b.edge(b9, b11, &[t]);

        b.params(b10, &[x]);
        b.ret(b10, &[Operand::reg_use(x)]);

        b.params(b11, &[y]);
        b.ret(b11, &[Operand::reg_use(y)]);

        b.region(b3, b3, &[b3], &[(b1, 0), (b2, 1)], &[(0, b5), (1, b6)]);
        b.region(b9, b9, &[b9], &[(b7, 0), (b8, 1)], &[(0, b10), (1, b11)]);

        let f = b.finish();
        run_and_check(&f, &env(8), mode).unwrap();
    }
}

/// A payload-shaped use *below the merge* of two arms is not
/// dominated by either arm and must be rejected by the SSA validator.
#[test]
fn payload_use_below_merge_is_rejected() {
    for mode in BOTH_MODES {
        let mut b = TestFunc::builder();
        let b0 = b.block();
        let b1 = b.block();
        let b2 = b.block();
        let b3 = b.block();
        let b5 = b.block();
        let b6 = b.block();
        let b7 = b.block();

        let ka = b.vreg(RegClass::Int);
        let kb = b.vreg(RegClass::Int);
        let k = b.vreg(RegClass::Int);
        let p1 = b.vreg(RegClass::Int);

        b.branch(b0);
        b.edge(b0, b1, &[]);
        b.edge(b0, b2, &[]);

        b.inst(b1, &[Operand::reg_def(ka)]);
        b.inst(b1, &[Operand::reg_def(p1)]);
        b.branch(b1);
        b.edge(b1, b3, &[ka]);

        b.inst(b2, &[Operand::reg_def(kb)]);
        b.branch(b2);
        b.edge(b2, b3, &[kb]);

        b.params(b3, &[k]);
        b.branch(b3);
        b.edge(b3, b5, &[]);
        b.edge(b3, b6, &[]);

        b.branch(b5);
        b.edge(b5, b7, &[]);

        b.branch(b6);
        b.edge(b6, b7, &[]);

        // Use below the merge: legal in neither flat nor
        // continuation-sensitive SSA.
        b.ret(b7, &[Operand::reg_use(p1)]);

        b.region(b3, b3, &[b3], &[(b1, 0), (b2, 1)], &[(0, b5), (1, b6)]);

        let f = b.finish();
        let opts = RegallocOptions {
            validate_ssa: true,
            algorithm: Algorithm::Ion,
            control_phi_mode: mode,
            ..Default::default()
        };
        match crate::run(&f, &env(8), &opts) {
            Err(RegAllocError::SSA(v, _)) => assert_eq!(v, p1),
            other => panic!("expected SSA error, got {:?}", other),
        }
    }
}

/// A "payload" defined in callsite B but consumed under arm A: its
/// definition does not dominate the label-0 callsite, so its liveness
/// escapes past the definition and reaches the function entry.
/// Returns the function and the offending vreg.
fn escaping_payload_shape() -> (TestFunc, VReg) {
    let mut b = TestFunc::builder();
    let b0 = b.block();
    let b1 = b.block();
    let b2 = b.block();
    let b3 = b.block();
    let b5 = b.block();
    let b6 = b.block();
    let b7 = b.block();

    let ka = b.vreg(RegClass::Int);
    let kb = b.vreg(RegClass::Int);
    let k = b.vreg(RegClass::Int);
    let p1 = b.vreg(RegClass::Int);

    b.branch(b0);
    b.edge(b0, b1, &[]);
    b.edge(b0, b2, &[]);

    b.inst(b1, &[Operand::reg_def(ka)]);
    b.branch(b1);
    b.edge(b1, b3, &[ka]);

    b.inst(b2, &[Operand::reg_def(kb)]);
    b.inst(b2, &[Operand::reg_def(p1)]);
    b.branch(b2);
    b.edge(b2, b3, &[kb]);

    b.params(b3, &[k]);
    b.branch(b3);
    b.edge(b3, b5, &[]);
    b.edge(b3, b6, &[]);

    let x = b.vreg(RegClass::Int);
    b.inst(b5, &[Operand::reg_def(x), Operand::reg_use(p1)]);
    b.branch(b5);
    b.edge(b5, b7, &[]);

    b.branch(b6);
    b.edge(b6, b7, &[]);

    b.ret(b7, &[]);

    b.region(b3, b3, &[b3], &[(b1, 0), (b2, 1)], &[(0, b5), (1, b6)]);

    (b.finish(), p1)
}

/// A payload whose def does not dominate its own callsite is invalid;
/// the validator rejects it, and with validation off, liveness still
/// fails cleanly (entry live-in) rather than panicking.
#[test]
fn payload_def_not_dominating_callsite_is_rejected() {
    for mode in BOTH_MODES {
        for validate in [true, false] {
            let (f, _) = escaping_payload_shape();
            let opts = RegallocOptions {
                validate_ssa: validate,
                algorithm: Algorithm::Ion,
                control_phi_mode: mode,
                ..Default::default()
            };
            match crate::run(&f, &env(8), &opts) {
                Err(RegAllocError::SSA(..)) | Err(RegAllocError::EntryLivein) => {}
                other => panic!(
                    "expected SSA/EntryLivein error (mode {:?}, validate {}), got {:?}",
                    mode, validate, other
                ),
            }
        }
    }
}

/// Drive the *entry-leak* net through the real pipeline and assert the
/// demotion set it produces from the final liveness.
///
/// The foreign-arm net runs first and stays silent here — the escaping
/// value is not live at any arm of a foreign label — so a non-empty
/// demotion set can only have come from the entry-leak net. Both modes
/// leak, by different routes: packed mode forces the payload live at
/// every callsite of its label via the synthetic payload→π transfer,
/// while ambient mode keeps it live across its own label's callsite
/// through the entry-edge filter. Either way the value escapes past
/// its definition and all of its roles must be demoted before retry.
#[test]
fn entry_leak_net_demotes_escaping_payload_end_to_end() {
    for mode in BOTH_MODES {
        let (f, p1) = escaping_payload_shape();

        // Pass A must classify the value as a payload, otherwise the
        // net is not what this test is exercising.
        let analysis = ControlPhiAnalysis::compute(&f, mode, &FxHashSet::default()).unwrap();
        assert!(
            analysis.payload_in_region(p1.vreg(), 0).is_some(),
            "pass A did not classify p1 as a payload in mode {:?}",
            mode
        );

        let attempt = init_once(&f, &env(8), mode);
        assert!(
            matches!(attempt.result, Err(RegAllocError::ControlPhi(_))),
            "expected a demotion request in mode {:?}, got {:?}",
            mode,
            attempt.result
        );
        assert!(
            attempt.foreign_arm.is_empty(),
            "expected the entry-leak net, but the foreign-arm net fired in mode {:?}: {:?}",
            mode,
            attempt.foreign_arm
        );
        assert_eq!(
            attempt.demotions,
            vec![(0, p1.vreg() as u32)],
            "entry-leak demotion set wrong in mode {:?}",
            mode
        );
        assert!(!attempt.demotions.is_empty());

        // Retrying with the role demoted must not re-classify it.
        let demoted: FxHashSet<(u32, u32)> = attempt.demotions.iter().copied().collect();
        let retried = ControlPhiAnalysis::compute(&f, mode, &demoted).unwrap();
        assert!(retried.payload_in_region(p1.vreg(), 0).is_none());
    }
}

/// Bad region facts are reported as ControlPhi errors.
#[test]
fn invalid_region_facts_are_rejected() {
    // Callsite whose successor is not the region entry.
    let mut b = TestFunc::builder();
    let b0 = b.block();
    let b1 = b.block();
    let b2 = b.block();
    let b3 = b.block();
    let b5 = b.block();
    let b6 = b.block();
    let b7 = b.block();

    let ka = b.vreg(RegClass::Int);
    let kb = b.vreg(RegClass::Int);
    let k = b.vreg(RegClass::Int);

    b.branch(b0);
    b.edge(b0, b1, &[]);
    b.edge(b0, b2, &[]);

    b.inst(b1, &[Operand::reg_def(ka)]);
    b.branch(b1);
    b.edge(b1, b3, &[ka]);

    b.inst(b2, &[Operand::reg_def(kb)]);
    b.branch(b2);
    b.edge(b2, b3, &[kb]);

    b.params(b3, &[k]);
    b.branch(b3);
    b.edge(b3, b5, &[]);
    b.edge(b3, b6, &[]);

    b.branch(b5);
    b.edge(b5, b7, &[]);

    b.branch(b6);
    b.edge(b6, b7, &[]);

    b.ret(b7, &[]);

    // b0 is not a callsite (its successors are not the entry).
    b.region(b3, b3, &[b3], &[(b0, 0), (b2, 1)], &[(0, b5), (1, b6)]);

    let f = b.finish();
    let opts = RegallocOptions {
        validate_ssa: true,
        algorithm: Algorithm::Ion,
        ..Default::default()
    };
    match crate::run(&f, &env(8), &opts) {
        Err(RegAllocError::ControlPhi(_)) => {}
        other => panic!("expected ControlPhi error, got {:?}", other),
    }
}

/// The fastalloc algorithm rejects functions with regions.
#[test]
fn fastalloc_rejects_regions() {
    let shape = basic_shape();
    let opts = RegallocOptions {
        validate_ssa: true,
        algorithm: Algorithm::Fastalloc,
        ..Default::default()
    };
    match crate::run(&shape.f, &env(8), &opts) {
        Err(RegAllocError::ControlPhi(_)) => {}
        other => panic!("expected ControlPhi error, got {:?}", other),
    }
}
