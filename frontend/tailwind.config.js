/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["Vazirmatn", "Segoe UI", "Tahoma", "sans-serif"],
        mono: ["Consolas", "ui-monospace", "SFMono-Regular", "monospace"],
      },
      colors: {
        brand: {
          50: "#eef6ff",
          100: "#d9ecff",
          500: "#1d4ed8",
          600: "#1e40af",
          700: "#1e3a8a",
          900: "#0f2147",
        },
      },
    },
  },
  plugins: [],
};
