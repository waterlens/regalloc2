/*
 * Released under the terms of the Apache 2.0 license with LLVM
 * exception. See `LICENSE` for details.
 */

//! Shared-body ("control-phi") region support.
//!
//! A control-phi region is one physical body shared by several
//! continuation contexts (see [`crate::ControlPhiRegion`] for the
//! structural contract). This module computes, per function:
//!
//! - validation of the declared region facts against the CFG;
//! - the *payload* classification: values defined outside a body,
//!   live across exactly one label's callsite→arm span, and never
//!   referenced inside the body. Such values are legal
//!   continuation-sensitive SSA even though their definitions do not
//!   dominate their post-arm uses in the flat CFG;
//! - for [`ControlPhiMode::Packed`], the synthetic packing tables:
//!   per-region, per-class, per-slot carrier vregs ("π vregs") that
//!   span the body, plus synthetic blockparam-shaped transfers
//!   payload→π on callsite→entry edges and π→payload on
//!   dispatch→arm edges. Payloads of different labels coalesce into
//!   one π via ordinary bundle merging, so body pressure is the
//!   *maximum* over labels rather than the sum;
//! - for [`ControlPhiMode::Ambient`], the per-label payload sets used
//!   to keep payload liveness from leaking into foreign callsites
//!   while their ranges cover the body in every context.
//!
//! The tables here are consumed by the Ion allocator's liveness and
//! move-resolution passes, by the SSA validator, and by the checker.

use crate::indexset::IndexSet;
use crate::{
    domtree, postorder, Block, ControlPhiMode, Function, FxHashMap, FxHashSet, OperandKind,
    RegAllocError, RegClass, VReg,
};
use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;
use smallvec::SmallVec;

/// One payload role of a vreg: legal in exactly one continuation
/// context of one region. A vreg may hold payload roles in several
/// (disjoint) regions.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PayloadEntry {
    pub region: u32,
    pub label: u32,
    pub class: RegClass,
    /// Packing slot within (region, class).
    pub slot: u32,
    /// Global vreg index of the carrier π vreg for (region, class,
    /// slot). Only meaningful in packed mode.
    pub pi_vreg: u32,
}

/// A carrier ("π") vreg description; global vreg index is
/// `num_vregs + position` in `ControlPhiAnalysis::pis`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PiInfo {
    pub class: RegClass,
}

/// A synthetic blockparam-shaped transfer recorded at the branch of
/// `from_block` (the block keying the `outs` table): the value of
/// `from_vreg` is transferred into `to_vreg` over the edge to
/// `to_block`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SyntheticOut {
    pub from_vreg: u32,
    pub from_class: RegClass,
    pub to_vreg: u32,
    pub to_block: Block,
}

/// The receiving half of a synthetic transfer, recorded at the start
/// of the block keying the `ins` table.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SyntheticIn {
    pub to_vreg: u32,
    pub from_block: Block,
}

/// Per-region lookup maps.
#[derive(Clone, Debug)]
pub(crate) struct RegionMaps {
    pub entry: Block,
    pub dispatch: Block,
    pub blocks: Vec<Block>,
    /// label -> callsite blocks. Several callsites may share one
    /// label (they all resume at that label's arm).
    pub callsites_of_label: FxHashMap<u32, SmallVec<[Block; 2]>>,
    /// label -> arm block (all labels, including labels sharing an
    /// arm block).
    pub arm_of_label: FxHashMap<u32, Block>,
    /// Arm blocks shared by more than one label of this region;
    /// payload treatment is disabled for their labels.
    pub multi_label_arms: FxHashSet<Block>,
}

/// The per-function control-phi analysis. Empty (`!self.active()`)
/// when the function declares no regions.
#[derive(Clone, Debug, Default)]
pub(crate) struct ControlPhiAnalysis {
    pub mode: ControlPhiMode,
    pub regions: Vec<RegionMaps>,
    /// Per block: region index if the block is a body member
    /// (including entry and dispatch).
    pub body_region: Vec<Option<u32>>,
    /// Per block: region index if the block is a region entry.
    pub entry_region: Vec<Option<u32>>,
    /// Callsite block -> (region, label).
    pub callsite_label: FxHashMap<Block, (u32, u32)>,
    /// Arm block -> all (region, label) pairs naming it.
    pub arm_labels: FxHashMap<Block, SmallVec<[(u32, u32); 2]>>,
    /// Payload roles per vreg.
    pub payload: FxHashMap<u32, SmallVec<[PayloadEntry; 1]>>,
    /// Per region: all payload vreg indices (ambient filtering).
    pub region_payload_vregs: Vec<Vec<u32>>,
    /// π vregs (packed mode); global index = `num_vregs + i`.
    pub pis: Vec<PiInfo>,
    /// `Function::num_vregs()` at analysis time.
    pub num_vregs: usize,
    /// Packed mode: per-block vreg indices to remove from the
    /// live-in set (π vregs at entries, payload vregs at arms).
    pub kills: FxHashMap<Block, SmallVec<[u32; 4]>>,
    /// Packed mode: per-block synthetic transfers at the branch.
    pub outs: FxHashMap<Block, SmallVec<[SyntheticOut; 4]>>,
    /// Packed mode: per-block synthetic receives at block start.
    pub ins: FxHashMap<Block, SmallVec<[SyntheticIn; 4]>>,
    /// Immediate dominators of the *summary-edge augmented graph*:
    /// the flat CFG with every dispatch→arm edge removed, every
    /// callsite→entry edge retained, and a summary edge
    /// callsiteℓ→armℓ added per callsite. Realizable paths between
    /// blocks outside all bodies correspond exactly to augmented paths,
    /// so dominance on this graph is continuation-sensitive
    /// must-dominance for out-of-body definitions and uses. Retaining
    /// callsite→entry also makes augmented dominance a sound sufficient
    /// condition when the use lies inside a body.
    pub aug_idom: Vec<Block>,
    /// Successors of the augmented graph, per block.
    aug_succs: Vec<Vec<Block>>,
    /// Predecessors of the augmented graph, per block.
    aug_preds: Vec<Vec<Block>>,
}

impl ControlPhiAnalysis {
    pub fn active(&self) -> bool {
        !self.regions.is_empty()
    }

    /// Total number of vregs including π carriers.
    pub fn num_vregs_incl_pis(&self) -> usize {
        self.num_vregs + self.pis.len()
    }

    /// The payload role of `vreg` in region `region`, if any.
    pub fn payload_in_region(&self, vreg: usize, region: u32) -> Option<&PayloadEntry> {
        self.payload
            .get(&(vreg as u32))?
            .iter()
            .find(|e| e.region == region)
    }

    /// In ambient mode, should propagation of `vreg`'s liveness from
    /// region-entry block `block` into predecessor `pred` be
    /// suppressed? True for payloads of the region whose label does
    /// not match `pred`'s callsite label.
    pub fn ambient_suppress(&self, block: Block, pred: Block, vreg: usize) -> bool {
        if self.mode != ControlPhiMode::Ambient {
            return false;
        }
        let Some(region) = self.entry_region.get(block.index()).copied().flatten() else {
            return false;
        };
        let Some(entry) = self.payload_in_region(vreg, region) else {
            return false;
        };
        match self.callsite_label.get(&pred) {
            Some(&(r, label)) => r != region || label != entry.label,
            // Validation guarantees all entry preds are callsites;
            // be conservative if not.
            None => true,
        }
    }

    /// Remove from `set` every payload of `region` whose label is not
    /// `label` (ambient-mode edge filtering).
    pub fn filter_foreign_payloads(&self, region: u32, label: u32, set: &mut IndexSet) {
        for &v in &self.region_payload_vregs[region as usize] {
            let keep = self
                .payload_in_region(v as usize, region)
                .map_or(false, |e| e.label == label);
            if !keep {
                set.set(v as usize, false);
            }
        }
    }

    /// Payload roles disproved by final liveness because the payload
    /// is live-in at an arm belonging to another label of its region.
    ///
    /// This is kept as a separate query so the allocator's
    /// demote-and-retry safety boundary can be tested with adversarial
    /// final-live-in sets independently of pass A's approximation.
    pub fn foreign_arm_demotions(&self, liveins: &[IndexSet]) -> Vec<(u32, u32)> {
        let mut demotions = Vec::new();
        for (r, region) in self.regions.iter().enumerate() {
            for &v in &self.region_payload_vregs[r] {
                let Some(payload_label) = self
                    .payload_in_region(v as usize, r as u32)
                    .map(|e| e.label)
                else {
                    continue;
                };
                let live_at_foreign_arm = region.arm_of_label.iter().any(|(&label, &arm)| {
                    label != payload_label && liveins[arm.index()].get(v as usize)
                });
                if live_at_foreign_arm {
                    trace!(
                        "control-phi payload v{} of region {} is live-in at a foreign \
                         arm; demoting",
                        v,
                        r
                    );
                    demotions.push((r as u32, v));
                }
            }
        }
        demotions.sort_unstable();
        demotions.dedup();
        demotions
    }

    /// Payload roles held by values whose final liveness reaches the
    /// function entry. All roles of each leaked payload value must be
    /// demoted before retrying.
    pub fn entry_leak_demotions(&self, entry_liveins: &IndexSet) -> Vec<(u32, u32)> {
        let mut demotions = Vec::new();
        for v in entry_liveins.iter() {
            if let Some(entries) = self.payload.get(&(v as u32)) {
                for e in entries {
                    trace!(
                        "control-phi payload v{} of region {} leaks to the function \
                         entry; demoting",
                        v,
                        e.region
                    );
                    demotions.push((e.region, v as u32));
                }
            }
        }
        demotions.sort_unstable();
        demotions.dedup();
        demotions
    }

    /// Is the flat-dominance-violating use of a value defined in
    /// `def_block` at `use_block` justified continuation-sensitively?
    ///
    /// True iff `def_block` lies outside every region body and
    /// dominates `use_block` in the summary-edge augmented graph:
    /// every realizable path to the use then passes the definition.
    ///
    /// The use may lie *inside* a body (of a downstream region): the
    /// augmented graph keeps callsite→entry edges and body-internal
    /// edges, so its dominance is exactly the "every realizable path
    /// into this body, under every one of its labels, has executed
    /// the definition" condition — which is what a context-oblivious
    /// body requires. Definitions inside a body are still rejected:
    /// paths through their region are summarized away, so their
    /// dominance would be under-defined; body-defined values must
    /// flow out through resume arguments instead.
    pub fn justify_use(&self, def_block: Block, use_block: Block) -> bool {
        if !def_block.is_valid() || !use_block.is_valid() {
            return false;
        }
        let def_in_body = self
            .body_region
            .get(def_block.index())
            .copied()
            .flatten()
            .is_some();
        if def_in_body {
            return false;
        }
        domtree::dominates(&self.aug_idom, def_block, use_block)
    }

    /// Compute the analysis for `func` under `mode`. Validates the
    /// declared region facts; returns an error if they do not match
    /// the CFG.
    ///
    /// `demoted` lists `(region, vreg)` payload roles that liveness
    /// has proven unsound (the value is realizably live through the
    /// region body under another label — see the demote-and-retry
    /// loop in `ion::run`); they are classified as ordinary
    /// (flat/ambient) values instead.
    pub fn compute<F: Function>(
        func: &F,
        mode: ControlPhiMode,
        demoted: &FxHashSet<(u32, u32)>,
    ) -> Result<ControlPhiAnalysis, RegAllocError> {
        let regions = func.control_phi_regions();
        if regions.is_empty() {
            return Ok(ControlPhiAnalysis::default());
        }

        let mut this = ControlPhiAnalysis {
            mode,
            num_vregs: func.num_vregs(),
            ..ControlPhiAnalysis::default()
        };
        this.validate_and_build_maps(func)?;
        this.compute_augmented_domtree(func)?;
        let liveins = this.pass_a_liveness(func)?;
        this.classify(func, &liveins, demoted)?;
        Ok(this)
    }

    /// Build the dominator tree of the summary-edge augmented graph
    /// (see `aug_idom`).
    fn compute_augmented_domtree<F: Function>(&mut self, func: &F) -> Result<(), RegAllocError> {
        let nb = func.num_blocks();

        // Materialize augmented successor and predecessor lists.
        let mut aug_succs: Vec<Vec<Block>> = Vec::with_capacity(nb);
        for b in 0..nb {
            let block = Block::new(b);
            if let Some(&(region, label)) = self.callsite_label.get(&block) {
                // Callsite: keep the flat edge into the body (paths
                // through the body to its abnormal exits are
                // realizable, and demand arising *inside* the body
                // must keep flowing to the callsites), and add the
                // summary edge to the label's arm (standing for the
                // body span on normal paths, whose dispatch→arm edges
                // are removed below).
                let entry = self.regions[region as usize].entry;
                let arm = self.regions[region as usize].arm_of_label[&label];
                aug_succs.push(vec![entry, arm]);
                continue;
            }
            let is_dispatch = self
                .body_region
                .get(b)
                .copied()
                .flatten()
                .map_or(false, |r| self.regions[r as usize].dispatch == block);
            if is_dispatch {
                let r = self.body_region[b].unwrap();
                // Drop the labeled arm edges; keep any other
                // successors (e.g. a default target).
                let succs: Vec<Block> = func
                    .block_succs(block)
                    .iter()
                    .copied()
                    .filter(|s| {
                        self.arm_labels
                            .get(s)
                            .map_or(true, |labels| !labels.iter().any(|&(ar, _)| ar == r))
                    })
                    .collect();
                aug_succs.push(succs);
                continue;
            }
            aug_succs.push(func.block_succs(block).to_vec());
        }
        let mut aug_preds: Vec<Vec<Block>> = vec![Vec::new(); nb];
        for b in 0..nb {
            for &s in &aug_succs[b] {
                aug_preds[s.index()].push(Block::new(b));
            }
        }

        let mut visited = Vec::new();
        let mut post_ord = Vec::new();
        postorder::calculate(
            nb,
            func.entry_block(),
            &mut visited,
            &mut post_ord,
            |block| &aug_succs[block.index()][..],
        )
        .map_err(|_| RegAllocError::ControlPhi("augmented graph postorder failed"))?;

        let mut scratch = Vec::new();
        domtree::calculate(
            nb,
            |block| &aug_preds[block.index()][..],
            &post_ord,
            &mut scratch,
            &mut self.aug_idom,
            func.entry_block(),
        );
        self.aug_succs = aug_succs;
        self.aug_preds = aug_preds;
        Ok(())
    }

    fn validate_and_build_maps<F: Function>(&mut self, func: &F) -> Result<(), RegAllocError> {
        let err = RegAllocError::ControlPhi;
        let nb = func.num_blocks();
        let regions = func.control_phi_regions();
        self.body_region = vec![None; nb];
        self.entry_region = vec![None; nb];

        // First map all bodies so cross-region checks can see them.
        for (r, region) in regions.iter().enumerate() {
            if region.blocks.is_empty() {
                return Err(err("region body must be non-empty"));
            }
            for &b in &region.blocks {
                if b.index() >= nb {
                    return Err(err("region body block out of range"));
                }
                if self.body_region[b.index()].is_some() {
                    return Err(err("region bodies must be disjoint and duplicate-free"));
                }
                self.body_region[b.index()] = Some(r as u32);
            }
            if region.entry.index() >= nb
                || self.body_region[region.entry.index()] != Some(r as u32)
            {
                return Err(err("region entry must be a member of its body"));
            }
            if region.dispatch.index() >= nb
                || self.body_region[region.dispatch.index()] != Some(r as u32)
            {
                return Err(err("region dispatch must be a member of its body"));
            }
            if region.entry == func.entry_block() {
                return Err(err("region entry must not be the function entry block"));
            }
            self.entry_region[region.entry.index()] = Some(r as u32);
        }

        for (r, region) in regions.iter().enumerate() {
            let r32 = r as u32;
            let mut maps = RegionMaps {
                entry: region.entry,
                dispatch: region.dispatch,
                blocks: region.blocks.clone(),
                callsites_of_label: FxHashMap::default(),
                arm_of_label: FxHashMap::default(),
                multi_label_arms: FxHashSet::default(),
            };

            // Callsites. Several callsites may share one label; a
            // single block may appear only once (a block has one
            // branch and thus one label).
            for &(cs, label) in &region.callsites {
                if cs.index() >= nb {
                    return Err(err("callsite block out of range"));
                }
                if self.body_region[cs.index()].is_some() {
                    return Err(err("callsite block must not be a body member"));
                }
                match self.callsite_label.insert(cs, (r32, label)) {
                    Some(prev) if prev == (r32, label) => {
                        // Duplicate identical entry; ignore.
                        continue;
                    }
                    Some(_) => {
                        return Err(err("block is a callsite for more than one label"));
                    }
                    None => {}
                }
                maps.callsites_of_label.entry(label).or_default().push(cs);
                if func.block_succs(cs) != &[region.entry] {
                    return Err(err(
                        "callsite must have the region entry as unique successor",
                    ));
                }
            }

            // Entry preds must be exactly the callsites.
            let callsite_set: FxHashSet<Block> = region.callsites.iter().map(|&(b, _)| b).collect();
            let pred_set: FxHashSet<Block> =
                func.block_preds(region.entry).iter().copied().collect();
            if callsite_set != pred_set {
                return Err(err(
                    "region entry predecessors must be exactly the callsite blocks",
                ));
            }

            // Arms.
            let dispatch_succs: FxHashSet<Block> =
                func.block_succs(region.dispatch).iter().copied().collect();
            for &(label, arm) in &region.arms {
                if arm.index() >= nb {
                    return Err(err("arm block out of range"));
                }
                if self.body_region[arm.index()].is_some() {
                    return Err(err("arm block must not be a body member"));
                }
                if let Some(prev) = maps.arm_of_label.insert(label, arm) {
                    let _ = prev;
                    return Err(err("duplicate arm label in region"));
                }
                if maps.callsites_of_label.get(&label).is_none() {
                    return Err(err("arm label has no matching callsite label"));
                }
                for &p in func.block_preds(arm) {
                    if p != region.dispatch {
                        return Err(err("arm must have the dispatch as its only predecessor"));
                    }
                }
                if !dispatch_succs.contains(&arm) {
                    return Err(err("arm must be a successor of the dispatch block"));
                }
                self.arm_labels.entry(arm).or_default().push((r32, label));
            }
            for &(_, cs_label) in &region.callsites {
                if maps.arm_of_label.get(&cs_label).is_none() {
                    return Err(err("callsite label has no matching arm label"));
                }
            }

            // Labels sharing one arm block disable payload treatment
            // for those labels.
            let mut arm_seen: FxHashMap<Block, u32> = FxHashMap::default();
            for &(_, arm) in &region.arms {
                *arm_seen.entry(arm).or_insert(0) += 1;
            }
            for (&arm, &count) in &arm_seen {
                if count > 1 {
                    maps.multi_label_arms.insert(arm);
                }
            }

            // Body-internal shape: non-entry body blocks are reachable
            // only from within the body.
            for &b in &region.blocks {
                if b == region.entry {
                    continue;
                }
                for &p in func.block_preds(b) {
                    if self.body_region[p.index()] != Some(r32) {
                        return Err(err(
                            "non-entry body block must have only body-internal predecessors",
                        ));
                    }
                }
            }

            self.regions.push(maps);
        }

        Ok(())
    }

    /// Is edge `from`→`to` a dispatch→arm edge of some region? These
    /// edges are cut in the pass-A liveness used for classification.
    fn is_dispatch_arm_edge(&self, from: Block, to: Block) -> bool {
        let Some(r) = self.body_region.get(from.index()).copied().flatten() else {
            return false;
        };
        if self.regions[r as usize].dispatch != from {
            return false;
        }
        self.arm_labels
            .get(&to)
            .map_or(false, |labels| labels.iter().any(|&(lr, _)| lr == r))
    }

    /// Backward liveness over the summary-edge augmented graph. Under
    /// its edges, an arm's live-in set is exactly the demand
    /// realizable in that label's continuation context — including
    /// demand that continues through further (chained) regions via
    /// their summary edges — while body live-ins contain only the
    /// body's own demand (values that must be handled flatly).
    ///
    /// Branch args still count as uses at their branch, except args
    /// on removed dispatch→arm edges (accounted separately as body
    /// references).
    fn pass_a_liveness<F: Function>(&self, func: &F) -> Result<Vec<IndexSet>, RegAllocError> {
        let nb = func.num_blocks();
        let mut liveins: Vec<IndexSet> = (0..nb).map(|_| IndexSet::new()).collect();
        let mut liveouts: Vec<IndexSet> = (0..nb).map(|_| IndexSet::new()).collect();

        let mut queue: VecDeque<Block> = VecDeque::new();
        let mut queue_set: FxHashSet<Block> = FxHashSet::default();
        for b in (0..nb).rev() {
            let b = Block::new(b);
            queue.push_back(b);
            queue_set.insert(b);
        }

        while let Some(block) = queue.pop_front() {
            queue_set.remove(&block);
            let insns = func.block_insns(block);
            if insns.len() == 0 {
                return Err(RegAllocError::BB(block));
            }
            let mut live = liveouts[block.index()].clone();

            if func.is_branch(insns.last()) {
                for (i, &succ) in func.block_succs(block).iter().enumerate() {
                    if self.is_dispatch_arm_edge(block, succ) {
                        continue;
                    }
                    for &param in func.branch_blockparams(block, insns.last(), i) {
                        live.set(param.vreg(), true);
                    }
                }
            }

            for inst in insns.iter().rev() {
                for op in func.inst_operands(inst) {
                    if op.as_fixed_nonallocatable().is_some() {
                        continue;
                    }
                    if let OperandKind::Def = op.kind() {
                        live.set(op.vreg().vreg(), false);
                    }
                }
                for op in func.inst_operands(inst) {
                    if op.as_fixed_nonallocatable().is_some() {
                        continue;
                    }
                    if let OperandKind::Use = op.kind() {
                        live.set(op.vreg().vreg(), true);
                    }
                }
            }

            for &param in func.block_params(block) {
                live.set(param.vreg(), false);
            }

            for &pred in &self.aug_preds[block.index()] {
                if liveouts[pred.index()].union_with(&live) {
                    if queue_set.insert(pred) {
                        queue.push_back(pred);
                    }
                }
            }

            liveins[block.index()] = live;
        }

        Ok(liveins)
    }

    fn classify<F: Function>(
        &mut self,
        func: &F,
        liveins: &[IndexSet],
        demoted: &FxHashSet<(u32, u32)>,
    ) -> Result<(), RegAllocError> {
        let num_vregs = self.num_vregs;
        let oob = || RegAllocError::ControlPhi("vreg index out of range");

        // Def blocks and classes. Vregs with multiple definitions
        // (permitted under `allow_multiple_vreg_defs`) are marked and
        // excluded from payload classification.
        let mut def_block: Vec<Block> = vec![Block::invalid(); num_vregs];
        let mut multi_def: Vec<bool> = vec![false; num_vregs];
        let mut class_of: Vec<Option<RegClass>> = vec![None; num_vregs];
        let note = |vreg: VReg,
                    def_in: Option<Block>,
                    def_block: &mut Vec<Block>,
                    multi_def: &mut Vec<bool>,
                    class_of: &mut Vec<Option<RegClass>>|
         -> Result<(), RegAllocError> {
            let idx = vreg.vreg();
            if idx >= num_vregs {
                return Err(oob());
            }
            class_of[idx] = Some(vreg.class());
            if let Some(b) = def_in {
                if def_block[idx].is_valid() {
                    multi_def[idx] = true;
                }
                def_block[idx] = b;
            }
            Ok(())
        };
        for b in 0..func.num_blocks() {
            let block = Block::new(b);
            for &param in func.block_params(block) {
                note(
                    param,
                    Some(block),
                    &mut def_block,
                    &mut multi_def,
                    &mut class_of,
                )?;
            }
            let insns = func.block_insns(block);
            for inst in insns.iter() {
                for op in func.inst_operands(inst) {
                    if op.as_fixed_nonallocatable().is_some() {
                        continue;
                    }
                    let def_in = if let OperandKind::Def = op.kind() {
                        Some(block)
                    } else {
                        None
                    };
                    note(
                        op.vreg(),
                        def_in,
                        &mut def_block,
                        &mut multi_def,
                        &mut class_of,
                    )?;
                }
            }
            if func.is_branch(insns.last()) {
                for i in 0..func.block_succs(block).len() {
                    for &arg in func.branch_blockparams(block, insns.last(), i) {
                        note(arg, None, &mut def_block, &mut multi_def, &mut class_of)?;
                    }
                }
            }
        }

        // Per-region: union of body live-ins, and values referenced
        // by the body (including dispatch→arm branch args, which
        // pass A cut).
        let nregions = self.regions.len();
        let mut body_live: Vec<IndexSet> = (0..nregions).map(|_| IndexSet::new()).collect();
        let mut body_used: FxHashSet<(u32, u32)> = FxHashSet::default();
        for (r, region) in self.regions.iter().enumerate() {
            for &b in &region.blocks {
                body_live[r].union_with(&liveins[b.index()]);
                let insns = func.block_insns(b);
                for inst in insns.iter() {
                    for op in func.inst_operands(inst) {
                        if op.as_fixed_nonallocatable().is_some() {
                            continue;
                        }
                        body_used.insert((r as u32, op.vreg().vreg() as u32));
                    }
                }
                if func.is_branch(insns.last()) {
                    for i in 0..func.block_succs(b).len() {
                        for &arg in func.branch_blockparams(b, insns.last(), i) {
                            body_used.insert((r as u32, arg.vreg() as u32));
                        }
                    }
                }
            }
        }

        // Candidate tags: per (region, vreg), the labels at whose arm
        // the vreg is live-in.
        let mut tags: FxHashMap<(u32, u32), SmallVec<[u32; 2]>> = FxHashMap::default();
        for (r, region) in self.regions.iter().enumerate() {
            for (&label, &arm) in &region.arm_of_label {
                if region.multi_label_arms.contains(&arm) {
                    continue;
                }
                trace!(
                    "control-phi region {} label {} arm {:?} pass-A livein: {:?}",
                    r,
                    label,
                    arm,
                    liveins[arm.index()]
                );
                for v in liveins[arm.index()].iter() {
                    if v >= num_vregs {
                        continue;
                    }
                    tags.entry((r as u32, v as u32)).or_default().push(label);
                }
            }
        }

        // Payload classification.
        self.region_payload_vregs = vec![Vec::new(); nregions];
        // (region, class, label) -> sorted payload vregs.
        let mut per_label: FxHashMap<(u32, u8, u32), Vec<u32>> = FxHashMap::default();
        let mut sorted_tags: Vec<(&(u32, u32), &SmallVec<[u32; 2]>)> = tags.iter().collect();
        sorted_tags.sort_by_key(|(&(r, v), _)| (r, v));
        for (&(r, v), labels) in sorted_tags {
            let reject = |why: &str| {
                trace!("control-phi candidate v{v} region {r}: rejected ({why})");
            };
            if labels.len() != 1 {
                reject("multiple labels");
                continue;
            }
            if demoted.contains(&(r, v)) {
                reject("demoted by liveness");
                continue;
            }
            let label = labels[0];
            if body_live[r as usize].get(v as usize) {
                reject("live in body");
                continue;
            }
            if body_used.contains(&(r, v)) {
                reject("referenced by body");
                continue;
            }
            let db = def_block[v as usize];
            if !db.is_valid() {
                // Never defined; the SSA validator will reject.
                reject("no def");
                continue;
            }
            if multi_def[v as usize] {
                reject("multiple defs");
                continue;
            }
            if self.body_region[db.index()] == Some(r) {
                reject("defined in body");
                continue;
            }
            let Some(class) = class_of[v as usize] else {
                reject("unknown class");
                continue;
            };
            per_label
                .entry((r, class as u8, label))
                .or_default()
                .push(v);
        }

        // Slot assignment and π creation (deterministic order).
        let mut keys: Vec<(u32, u8, u32)> = per_label.keys().copied().collect();
        keys.sort();
        // (region, class) -> slot count so far per label; π indices
        // assigned lazily per (region, class, slot).
        let mut pi_of: FxHashMap<(u32, u8, u32), u32> = FxHashMap::default();
        for &(r, class8, label) in &keys {
            let vregs = per_label.get(&(r, class8, label)).unwrap().clone();
            let class = match class8 {
                0 => RegClass::Int,
                1 => RegClass::Float,
                _ => RegClass::Vector,
            };
            for (slot, &v) in vregs.iter().enumerate() {
                let slot = slot as u32;
                let pi_vreg = *pi_of.entry((r, class8, slot)).or_insert_with(|| {
                    let idx = (num_vregs + self.pis.len()) as u32;
                    self.pis.push(PiInfo { class });
                    idx
                });
                self.payload.entry(v).or_default().push(PayloadEntry {
                    region: r,
                    label,
                    class,
                    slot,
                    pi_vreg,
                });
                self.region_payload_vregs[r as usize].push(v);
            }
        }
        for list in &mut self.region_payload_vregs {
            list.sort_unstable();
            list.dedup();
        }

        // Packed-mode synthetic tables.
        if self.mode == ControlPhiMode::Packed {
            for (&v, entries) in &self.payload {
                for e in entries {
                    let region = &self.regions[e.region as usize];
                    let arm = region.arm_of_label[&e.label];
                    for &callsite in &region.callsites_of_label[&e.label] {
                        self.outs.entry(callsite).or_default().push(SyntheticOut {
                            from_vreg: v,
                            from_class: e.class,
                            to_vreg: e.pi_vreg,
                            to_block: region.entry,
                        });
                        self.ins.entry(region.entry).or_default().push(SyntheticIn {
                            to_vreg: e.pi_vreg,
                            from_block: callsite,
                        });
                    }
                    self.outs
                        .entry(region.dispatch)
                        .or_default()
                        .push(SyntheticOut {
                            from_vreg: e.pi_vreg,
                            from_class: e.class,
                            to_vreg: v,
                            to_block: arm,
                        });
                    self.ins.entry(arm).or_default().push(SyntheticIn {
                        to_vreg: v,
                        from_block: region.dispatch,
                    });
                    self.kills.entry(arm).or_default().push(v);
                }
            }
            for (r, region) in self.regions.iter().enumerate() {
                let mut pi_list: Vec<u32> = self
                    .payload
                    .values()
                    .flatten()
                    .filter(|e| e.region == r as u32)
                    .map(|e| e.pi_vreg)
                    .collect();
                pi_list.sort_unstable();
                pi_list.dedup();
                if !pi_list.is_empty() {
                    self.kills
                        .entry(region.entry)
                        .or_default()
                        .extend(pi_list.iter().copied());
                }
            }
            // Deterministic table order (payload map iteration above
            // is hash-ordered).
            for list in self.outs.values_mut() {
                list.sort_unstable_by_key(|o| (o.from_vreg, o.to_vreg, o.to_block.raw_u32()));
            }
            for list in self.ins.values_mut() {
                list.sort_unstable_by_key(|i| (i.to_vreg, i.from_block.raw_u32()));
            }
            for list in self.kills.values_mut() {
                list.sort_unstable();
                list.dedup();
            }
        }

        if trace_enabled!() {
            let mut kills: Vec<(Block, &SmallVec<[u32; 4]>)> =
                self.kills.iter().map(|(&b, l)| (b, l)).collect();
            kills.sort_by_key(|&(b, _)| b.index());
            for (b, l) in kills {
                trace!("control-phi kills at {:?}: {:?}", b, l);
            }
            let mut payloads: Vec<(u32, Vec<PayloadEntry>)> = self
                .payload
                .iter()
                .map(|(&v, es)| (v, es.iter().copied().collect()))
                .collect();
            payloads.sort_by_key(|&(v, _)| v);
            for (v, entries) in payloads {
                for e in entries {
                    trace!(
                        "control-phi payload: v{} region {} label {} class {:?} slot {} pi v{}",
                        v,
                        e.region,
                        e.label,
                        e.class,
                        e.slot,
                        e.pi_vreg
                    );
                }
            }
        }

        Ok(())
    }
}
