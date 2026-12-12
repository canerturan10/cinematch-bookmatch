/** 1–5 yıldız puanı. */
// VARSAYIM: Arayüz yalnızca tam yıldız verir; 0,5 adımlı puanlar API'de geçerli ama arayüzde yok.
export default function Stars({ value, onChange, disabled }) {
  return (
    <div className="flex" role="radiogroup" aria-label="Puan">
      {[1, 2, 3, 4, 5].map((n) => (
        <button
          key={n}
          type="button"
          role="radio"
          aria-checked={value === n}
          aria-label={`${n} yıldız`}
          disabled={disabled}
          onClick={() => onChange(n)}
          className={`px-0.5 text-sm leading-none ${value != null && n <= value ? "text-content" : "text-ink-500 hover:text-zinc-300"}`}
        >
          ★
        </button>
      ))}
    </div>
  );
}
