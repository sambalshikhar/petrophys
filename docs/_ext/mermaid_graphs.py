"""Mermaid flowcharts in the docs: a ``mermaid`` directive the browser draws.

The directive writes the diagram source into ``<pre class="mermaid">``; the
page loads Mermaid only where a diagram is, and ``_static/mermaid-graphs.js``
draws it in the light or dark colours of the page.
"""

import html

from docutils import nodes
from docutils.parsers.rst import Directive, directives

MERMAID_JS = "https://cdn.jsdelivr.net/npm/mermaid@10.9.1/dist/mermaid.min.js"


class MermaidDirective(Directive):
    """Draw the content as a Mermaid diagram, with an optional caption."""

    has_content = True
    option_spec = {"caption": directives.unchanged}

    def run(self):
        source = "\n".join(self.content).strip()
        if not source:
            raise self.error("The mermaid directive needs the diagram source as its content.")
        markup = f'<figure class="ph-diagram"><pre class="mermaid">{html.escape(source)}</pre>'
        caption = self.options.get("caption")
        if caption:
            markup += f"<figcaption>{html.escape(caption)}</figcaption>"
        markup += "</figure>"
        return [nodes.raw("", markup, format="html")]


def _add_mermaid(app, pagename, templatename, context, doctree):
    """Load Mermaid on the pages that hold a diagram, and only there."""
    if 'class="mermaid"' in context.get("body", ""):
        app.add_js_file(MERMAID_JS)
        app.add_js_file("mermaid-graphs.js")


def setup(app):
    app.add_directive("mermaid", MermaidDirective)
    app.connect("html-page-context", _add_mermaid)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
