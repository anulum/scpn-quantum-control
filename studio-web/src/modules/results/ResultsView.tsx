// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Quantum Control — lazy original evidence surfaces

import { useEffect, useRef } from "react";
import type { ReactNode } from "react";
import { ControlInspector } from "./ControlInspector";
import { controlInstrument } from "./controlInstrument";
import { LearningInspector } from "./LearningInspector";
import { learningInstrument } from "./learningInstrument";
import { TopologyInspector } from "./TopologyInspector";
import { topologyInstrument } from "./topologyInstrument";
import { SensingInspector } from "./SensingInspector";
import { sensingInstrument } from "./sensingInstrument";
import { GradientDebugger } from "./GradientDebugger";
import { gradientUnits } from "./gradientDebugger";
import { MitigationInspector } from "./MitigationInspector";
import { mitigationInstrument } from "./mitigationInstrument";
import { PulseInspector } from "./PulseInspector";
import { pulseInstrument } from "./pulseInstrument";
import { QecInspector } from "./QecInspector";
import { qecInstrument } from "./qecInstrument";
import { ResultLoader } from "./ResultLoader";
import type { ResultLoaderProps } from "./ResultLoader";
import { EvidenceViewer } from "../../shared/evidence/EvidenceViewer";
import { ProgramADReplayCard } from "../../shared/browser/ProgramADReplayCard";
import { SupportMatrixGrid } from "../../shared/browser/SupportMatrixGrid";
import { GradientPlanExplanation } from "../../shared/browser/GradientPlanExplanation";
import { ScorecardTable } from "../../shared/browser/ScorecardTable";
import { Unverifiable } from "../../shared/browser/Unverifiable";
import { programAdUnit } from "../../shared/browser/programAd";
import { gradientPlanExplanations, scorecard, supportMatrix } from "../../shared/browser/data";

/** Evidence artefacts of the Results view, each as its guarded parser returned it. */
export interface ResultsEvidence {
  /** Program AD replay fixture. */ readonly replay: typeof programAdUnit;
  /** Gradient-plan explanations, also read by the gradient debugger. */
  readonly plans: typeof gradientPlanExplanations;
  /** Transform support matrix. */ readonly matrix: typeof supportMatrix;
  /** Baseline scorecard. */ readonly scorecard: typeof scorecard;
}
const committedEvidence: ResultsEvidence = {
  replay: programAdUnit,
  plans: gradientPlanExplanations,
  matrix: supportMatrix,
  scorecard,
};

/** Original evidence and replay owners retain their source identities and claim boundaries. */
export default function ResultsView({
  focusInstrument = false,
  focusGradientDebugger = false,
  focusQecInstrument = false,
  focusMitigationInstrument = false,
  focusPulseInstrument = false,
  focusSensingInstrument = false,
  focusControlInstrument = false,
  focusLearningInstrument = false,
  focusTopologyInstrument = false,
  plan = null,
  outcome = null,
  editors,
  evidence = committedEvidence,
}: ResultLoaderProps & {
  /** Focus the original replay target only after this lazy module has mounted. */
  focusInstrument?: boolean;
  /** Focus the gradient debugger after this lazy module has mounted. */
  focusGradientDebugger?: boolean;
  /** Focus the QEC and future-resource instrument after this lazy module has mounted. */
  focusQecInstrument?: boolean;
  /** Focus the mitigation and readout instrument after this lazy module has mounted. */
  focusMitigationInstrument?: boolean;
  /** Focus the pulse feasibility instrument after this lazy module has mounted. */
  focusPulseInstrument?: boolean;
  /** Focus sensing and entropy provenance after this module mounts. */
  focusSensingInstrument?: boolean;
  /** Focus control proposals and co-design after this module mounts. */
  focusControlInstrument?: boolean;
  /** Focus learning, forecasting and domain benchmarks after this module mounts. */
  focusLearningInstrument?: boolean;
  /** Focus symmetry, chimera and topology lenses after this module mounts. */
  focusTopologyInstrument?: boolean;
  /** Registered comparison and inspection controls supplied by the shell slot. */
  editors?: ReactNode;
  /** Parsed evidence artefacts; the committed ones by default. */
  evidence?: ResultsEvidence;
}) {
  const target = useRef<HTMLDivElement>(null);
  const debugger_ = useRef<HTMLDivElement>(null);
  const qec = useRef<HTMLDivElement>(null);
  const mitigation = useRef<HTMLDivElement>(null);
  const pulses = useRef<HTMLDivElement>(null);
  const sensing = useRef<HTMLDivElement>(null);
  const control = useRef<HTMLDivElement>(null);
  const learning = useRef<HTMLDivElement>(null);
  const topology = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (focusInstrument && target.current !== null) target.current.focus();
  }, [focusInstrument]);
  useEffect(() => {
    if (focusGradientDebugger && debugger_.current !== null) debugger_.current.focus();
  }, [focusGradientDebugger]);
  useEffect(() => {
    if (focusQecInstrument && qec.current !== null) qec.current.focus();
  }, [focusQecInstrument]);
  useEffect(() => {
    if (focusMitigationInstrument && mitigation.current !== null) mitigation.current.focus();
  }, [focusMitigationInstrument]);
  useEffect(() => {
    if (focusPulseInstrument && pulses.current !== null) pulses.current.focus();
  }, [focusPulseInstrument]);
  useEffect(() => {
    if (focusSensingInstrument && sensing.current !== null) sensing.current.focus();
  }, [focusSensingInstrument]);
  useEffect(() => {
    if (focusControlInstrument && control.current !== null) control.current.focus();
  }, [focusControlInstrument]);
  useEffect(() => {
    if (focusLearningInstrument && learning.current !== null) learning.current.focus();
  }, [focusLearningInstrument]);
  useEffect(() => {
    if (focusTopologyInstrument && topology.current !== null) topology.current.focus();
  }, [focusTopologyInstrument]);
  return (
    <article className="qsp-panel">
      <h3>Analyse</h3>
      <p>
        Inspect source-bound evidence or replay the committed browser fixture. These results are not
        attached to a requested revision by navigation.
      </p>
      <ResultLoader plan={plan} outcome={outcome} />
      {editors}
      <div id="/results/program-ad-replay" tabIndex={-1} ref={target}>
        {evidence.replay.ok ? (
          <ProgramADReplayCard unit={evidence.replay.value} />
        ) : (
          <Unverifiable
            surface="program_ad_replay_rational_20260714.json"
            reason={evidence.replay.reason}
          />
        )}
      </div>
      <div id="/results/gradient-debugger" tabIndex={-1} ref={debugger_}>
        <GradientDebugger plan={evidence.plans} units={gradientUnits} />
      </div>
      <div id="/results/qec-resources" tabIndex={-1} ref={qec}>
        <QecInspector instrument={qecInstrument} />
      </div>
      <div id="/results/mitigation" tabIndex={-1} ref={mitigation}>
        <MitigationInspector instrument={mitigationInstrument} />
      </div>
      <div id="/results/pulses" tabIndex={-1} ref={pulses}>
        <PulseInspector instrument={pulseInstrument} />
      </div>
      <div id="/results/sensing" tabIndex={-1} ref={sensing}>
        <SensingInspector instrument={sensingInstrument} />
      </div>
      <div id="/results/control" tabIndex={-1} ref={control}>
        <ControlInspector instrument={controlInstrument} />
      </div>
      <div id="/results/learning" tabIndex={-1} ref={learning}>
        <LearningInspector instrument={learningInstrument} />
      </div>
      <div id="/results/topology" tabIndex={-1} ref={topology}>
        <TopologyInspector instrument={topologyInstrument} />
      </div>
      <EvidenceViewer />
      {evidence.matrix.ok ? (
        <SupportMatrixGrid matrix={evidence.matrix.value} />
      ) : (
        <Unverifiable
          surface="differentiable_transform_support_matrix_20260708.json"
          reason={evidence.matrix.reason}
        />
      )}
      {evidence.plans.ok ? (
        <GradientPlanExplanation plans={evidence.plans.value} />
      ) : (
        <Unverifiable
          surface="gradient_plan_explanations_20260709.json"
          reason={evidence.plans.reason}
        />
      )}
      {evidence.scorecard.ok ? (
        <ScorecardTable scorecard={evidence.scorecard.value} />
      ) : (
        <Unverifiable
          surface="differentiable_baseline_scorecard_20260620.json"
          reason={evidence.scorecard.reason}
        />
      )}
    </article>
  );
}
