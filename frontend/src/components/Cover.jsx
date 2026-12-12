import { useState } from "react";
import { coverChain } from "../lib/cover.js";

/** Yüklenemeyen kapakta zincirdeki bir sonrakine geçer; en sonda yer tutucu. */
export default function Cover({ item, className = "" }) {
  const chain = coverChain(item);
  const [step, setStep] = useState(0);
  const src = chain[Math.min(step, chain.length - 1)];
  return (
    <img
      src={src}
      alt={item?.title ?? ""}
      loading="lazy"
      onError={() => setStep((s) => Math.min(s + 1, chain.length - 1))}
      className={`aspect-[2/3] w-full bg-ink-800 object-cover ${className}`}
    />
  );
}
