// Draw the workflow graphs with Mermaid in the page's light or dark colours,
// and draw them again when the reader switches the theme.
(function () {
  "use strict";

  // Node classes the graphs use: inp (a curve the well holds), par (a setting
  // or header value), calc (a calculation), dec (a decision), out (a curve the
  // step writes), skip (what is recorded when a step cannot run).
  const CLASSES = {
    light: {
      inp: "fill:#e7f4f2,stroke:#087f73,color:#0d3038",
      par: "fill:#e8eef7,stroke:#176b87,color:#0f2f4a",
      calc: "fill:#ffffff,stroke:#9aa0aa,color:#102a35",
      dec: "fill:#fdf3e1,stroke:#c88617,color:#5a3d06",
      out: "fill:#087f73,stroke:#065f56,color:#ffffff",
      skip: "fill:#fbeae5,stroke:#c85a3f,color:#6b2614",
    },
    dark: {
      inp: "fill:#12302d,stroke:#5fd1c4,color:#e6f4f2",
      par: "fill:#13263a,stroke:#6aa6d6,color:#dfe9f3",
      calc: "fill:#1c2226,stroke:#6b7780,color:#e3e8ea",
      dec: "fill:#33280f,stroke:#d9a441,color:#f6e7c4",
      out: "fill:#2a8c81,stroke:#5fd1c4,color:#ffffff",
      skip: "fill:#3a1d16,stroke:#e08a72,color:#f7ddd5",
    },
  };
  const THEME = {
    light: {
      primaryColor: "#ffffff", primaryBorderColor: "#9aa0aa", primaryTextColor: "#102a35",
      lineColor: "#5b6b73", textColor: "#102a35", clusterBkg: "#f5f8f8", clusterBorder: "#d8e0e3",
      edgeLabelBackground: "#ffffff", fontSize: "14px",
    },
    dark: {
      primaryColor: "#1c2226", primaryBorderColor: "#6b7780", primaryTextColor: "#e3e8ea",
      lineColor: "#9fb0b8", textColor: "#e3e8ea", clusterBkg: "#161b1e", clusterBorder: "#3a454b",
      edgeLabelBackground: "#131416", fontSize: "14px",
    },
  };

  function mode() {
    const chosen = document.body.dataset.theme;
    if (chosen === "dark" || chosen === "light") return chosen;
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }

  const blocks = Array.from(document.querySelectorAll("pre.mermaid"));
  blocks.forEach((block) => { block.dataset.source = block.textContent; });

  function draw() {
    if (!window.mermaid || !blocks.length) return;
    const current = mode();
    window.mermaid.initialize({
      startOnLoad: false, securityLevel: "strict", theme: "base",
      themeVariables: THEME[current],
      flowchart: { curve: "basis", htmlLabels: true, useMaxWidth: true },
    });
    const styles = Object.entries(CLASSES[current]).map(([name, style]) => `    classDef ${name} ${style}`).join("\n");
    blocks.forEach((block) => {
      block.removeAttribute("data-processed");
      block.textContent = `${block.dataset.source}\n${styles}`;
    });
    window.mermaid.run({ nodes: blocks }).catch(() => {});
  }

  // Mermaid sizes its labels with the font it measures: draw once fonts are in.
  const start = () => (document.fonts ? document.fonts.ready : Promise.resolve()).then(draw);
  if (document.readyState === "complete") start();
  else window.addEventListener("load", start);

  new MutationObserver(draw).observe(document.body, { attributes: true, attributeFilter: ["data-theme"] });
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
})();
