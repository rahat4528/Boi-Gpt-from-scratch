import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Boi-GPT Studio | Glass-Box Pure PyTorch LLM",
  description:
    "Interactive interpretability playground, epoch comparator, offline domain micro-trainer, and Transformer architecture lab for GPT-2 from scratch.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <head>
        <meta name="color-scheme" content="dark" />
      </head>
      <body className="min-h-screen bg-[#070b14] text-slate-100 antialiased selection:bg-cyan-500/30 selection:text-cyan-100">
        {children}
      </body>
    </html>
  );
}
