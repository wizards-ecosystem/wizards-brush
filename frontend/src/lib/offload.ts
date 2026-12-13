export type OffloadMode = "auto" | "on" | "off";

export const OFFLOAD_LABEL: Record<OffloadMode, string> = {
  auto: "Only when a model does not fit",
  on: "Always",
  off: "Never",
};

export const FORCED_OFFLOAD_NOTE =
  "CPU offload is forced on by LOCAL_OFFLOAD in .env (or the environment). Set it to auto, " +
  "the default, to keep models on the GPU when they fit: on a 16 GB card a 1024x1024 Z-Image " +
  "image then took 9.2 s instead of 17.1 s.";
