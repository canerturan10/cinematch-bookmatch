/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        ink: { 950: "#0b0b0f", 900: "#121218", 800: "#1b1b24", 700: "#272733", 500: "#6b6b7b" },
        content: "#f5b942", // İçerik payı (Goodreads sıcaklığı)
        collab: "#e5484d", // İşbirlikçi payı (Netflix kırmızısı)
      },
      fontFamily: { display: ["Georgia", "serif"] },
    },
  },
  plugins: [],
};
