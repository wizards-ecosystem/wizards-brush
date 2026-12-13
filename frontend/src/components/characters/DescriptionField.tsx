import { useId } from "react";
import { PROFILE_PROMPT_MAX } from "../../lib/characters";

export const GUIDANCE = {
  character:
    "Describe what stays the same: face, hair, build, age. Leave out clothes and setting, because this is sent with every image of this character.",
  outfit:
    "Describe the garments: cut, colour, material and how they are worn. Leave out the face and the setting.",
  style: "Describe the look: medium, palette, lighting and finish.",
  scene: "Describe the place: setting, time of day and the objects that define it.",
} as const;

/** The profile prompt: sent to the image model verbatim, with a counter against the server limit. */
export function DescriptionField({
  value,
  onChange,
  guidance,
  label = "Description",
}: {
  value: string;
  onChange: (value: string) => void;
  guidance: string;
  label?: string;
}) {
  const id = useId();
  const remaining = PROFILE_PROMPT_MAX - value.length;
  return (
    <div className="text-sm">
      <label htmlFor={id} className="label">
        {label}
      </label>
      <p id={`${id}-hint`} className="mb-1.5 text-xs text-muted">
        {guidance}
      </p>
      <textarea
        id={id}
        className="input min-h-24 text-sm leading-relaxed"
        maxLength={PROFILE_PROMPT_MAX}
        aria-describedby={`${id}-hint ${id}-count`}
        value={value}
        onChange={(event) => onChange(event.target.value)}
      />
      <div
        id={`${id}-count`}
        className={`technical mt-1 text-right text-[11px] ${remaining < 40 ? "text-warn" : "text-muted"}`}
      >
        {value.length} / {PROFILE_PROMPT_MAX}
      </div>
    </div>
  );
}
