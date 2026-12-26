import React from "react";
import type { ArchitectureChoice } from "../../shared/types";
import { ARCHITECTURE_CHOICES, architectureChoiceLabel } from "../../shared/brainArchitecture";
import { DEFAULT_MINI_BPW, MINI_BPW_PRESETS, type MiniBpwPreset } from "../../shared/miniBpw";
import "./brainArchitectureSelector.css";

const DESCRIPTION: Record<ArchitectureChoice, string> = {
  mini: "A smaller architecture with one-bit factors and a selectable packed-weight budget. Training and runtime memory are counted separately.",
  basic: "Compact plain ternary weights with shared scales, without extra per-connection strength or plasticity state.",
  standard: "The original foundation, with 16 connection-strength levels, plasticity and regional feedback.",
  ultra: "26 connection-strength levels with richer recurrent cortical processing and adaptive dynamics."
};

export function BrainArchitectureSelector({ value, disabled, onChange, miniBpw = DEFAULT_MINI_BPW, onMiniBpwChange }: {
  value: ArchitectureChoice; disabled?: boolean; onChange: (value: ArchitectureChoice) => void;
  miniBpw?: MiniBpwPreset; onMiniBpwChange?: (value: MiniBpwPreset) => void;
}) {
  const descriptionId = React.useId();
  const selectedBpw = `${miniBpw} BPW`;
  return <section className="brain-architecture-selector" aria-label="Brain architecture">
    <div className="working-memory-planner__choices" role="group" aria-label="Choose architecture">
      {ARCHITECTURE_CHOICES.map(choice => {
        const selectedMini = choice === "mini" && value === choice;
        const button = <button key={choice} type="button"
          className={value === choice ? "is-active" : undefined}
          aria-label={architectureChoiceLabel(choice)} aria-describedby={`${descriptionId}-${choice}`}
          aria-pressed={value === choice} disabled={disabled} onClick={() => onChange(choice)}>
          <strong>{architectureChoiceLabel(choice)}</strong>
          {selectedMini ? <small className="brain-architecture-selector__bpw-value">{selectedBpw}</small> : null}
          <small id={`${descriptionId}-${choice}`}>{DESCRIPTION[choice]}</small>
        </button>;
        return choice === "mini" ? <div key={choice} className="brain-architecture-selector__mini">
          {button}
          {selectedMini ? <div className="brain-architecture-selector__bpw-popover">
            <div className="brain-architecture-selector__bpw-track">
              <div className="brain-architecture-selector__bpw-stops" aria-hidden="true"><i /><i /><i /></div>
              <input type="range" min={0} max={MINI_BPW_PRESETS.length - 1} step={1}
                value={MINI_BPW_PRESETS.indexOf(miniBpw)} aria-label="Mini bits per weight"
                aria-valuetext={selectedBpw} disabled={disabled || !onMiniBpwChange}
                onChange={event => {
                  const preset = MINI_BPW_PRESETS[event.currentTarget.valueAsNumber];
                  if (preset !== undefined) onMiniBpwChange?.(preset);
                }} />
            </div>
            <div className="brain-architecture-selector__bpw-labels" aria-hidden="true">
              {MINI_BPW_PRESETS.map(preset => <span key={preset}>{preset} BPW</span>)}
            </div>
          </div> : null}
        </div> : button;
      })}
    </div>
    <p>Auto configures resources within this choice. These are design choices, not intelligence ratings.</p>
    {value === "mini" ? <p className="builder-note" role="status">Mini keeps its learned state on CPU and uses the primary storage pool. Acceleration can use compatible hardware for chat and training.</p> : null}
  </section>;
}
