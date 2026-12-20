const SYMBOLS: Record<string, string> = { INR: "₹", USD: "$", EUR: "€", GBP: "£" };

/** ₹27,688 for INR (Indian digit grouping); "THB 1,200" for codes without a symbol. */
export function money(amount: number | null | undefined, currency?: string | null): string {
  if (amount === null || amount === undefined) return "not available";
  const locale = currency === "INR" ? "en-IN" : "en-US";
  const number = Math.round(amount).toLocaleString(locale);
  const symbol = currency ? SYMBOLS[currency] : undefined;
  return symbol ? `${symbol}${number}` : `${currency ?? ""} ${number}`.trim();
}

const MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(" ");

/** "2027-02" -> "Feb 2027"; "2027-02-12" -> "Fri 12 Feb". */
export function monthLabel(yearMonth: string): string {
  const [year, month] = yearMonth.split("-");
  return `${MONTHS[Number(month) - 1]} ${year}`;
}

export function dayLabel(isoDate: string): string {
  const d = new Date(`${isoDate}T00:00:00`);
  const weekday = "Sun Mon Tue Wed Thu Fri Sat".split(" ")[d.getDay()];
  return `${weekday} ${d.getDate()} ${MONTHS[d.getMonth()]}`;
}

export function plural(n: number, word: string): string {
  return `${n} ${word}${n === 1 ? "" : "s"}`;
}

export function seconds(value: number | undefined): string {
  if (value === undefined) return "";
  return value < 10 ? `${value.toFixed(1)} s` : `${Math.round(value)} s`;
}

export function domain(url: string): string {
  try {
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return url;
  }
}

export function capitalise(text: string): string {
  return text ? text[0].toUpperCase() + text.slice(1) : text;
}
