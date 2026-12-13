// Alan ayarları (CLAUDE.md §6.4, §7, §10). Backend sözleşmesiyle aynı değerler.
export const DOMAINS = {
  movie: {
    id: "movie",
    label: "Film",
    noun: "film",
    prefix: "movie:",
    recommendPath: "/recommend/movies",
    healthKey: "movies",
    starValue: 1, // 1★ = 1 puan (0,5–5,0 ölçeği)
    likeMin: 4.0,
    defaultLikeText: "4,5★",
    placeholder: "Sevdiğin bir filmi ara… (ör. Matrix, Amélie)",
  },
  book: {
    id: "book",
    label: "Kitap",
    noun: "kitap",
    prefix: "book:",
    recommendPath: "/recommend/books",
    healthKey: "books",
    // VARSAYIM: Kitap ölçeği 1–10; arayüz tam yıldız kararına uyar, 1★ = 2 puan (2–10).
    starValue: 2,
    likeMin: 7.0,
    defaultLikeText: "9/10",
    placeholder: "Sevdiğin bir kitabı ara… (ör. Da Vinci Code, Tolkien)",
  },
};

export const ratingToStars = (rating, domain) =>
  rating == null ? null : Math.round(rating / domain.starValue);
