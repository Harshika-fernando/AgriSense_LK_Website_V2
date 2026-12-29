"""Portable, server-side PDF exports; no browser or external image service needed."""
from io import BytesIO
from xml.sax.saxutils import escape
from datetime import datetime, timezone, timedelta
from threading import Lock
import math

from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, LongTable, TableStyle, Image

GREEN = colors.HexColor("#185b42")
INK = colors.HexColor("#163a2c")
MUTED = colors.HexColor("#51665a")
PAPER = colors.HexColor("#edf4e9")
LOCK = Lock()


def chart_png(fig):
    """Render data from the displayed Plotly figure to a static print chart."""
    with LOCK:
        bar_count = max((len(t.y) for t in fig.data if t.type == "bar" and t.orientation == "h"), default=0)
        canvas = Figure(figsize=(8.5, max(3.3, bar_count * .24 + 1)), dpi=130, facecolor="white")
        FigureCanvasAgg(canvas)
        ax = canvas.subplots()
        for tr in fig.data:
            line = getattr(tr, "line", None)
            marker = getattr(tr, "marker", None)
            color = getattr(line, "color", None) or getattr(marker, "color", None)
            if not isinstance(color, str):
                if tr.type == "bar" and marker is not None and getattr(marker, "color", None) is not None:
                    color = list(marker.color)
                else:
                    color = "#397d60"
            if tr.type == "bar":
                if tr.orientation == "h":
                    ax.barh(list(tr.y), list(tr.x), color=color, label=tr.name or None)
                    if fig.layout.yaxis.autorange == "reversed":
                        ax.invert_yaxis()
                else:
                    ax.bar(list(tr.x), list(tr.y), color=color, label=tr.name or None)
            else:
                y = [float(v) if v is not None else math.nan for v in tr.y]
                ax.plot(list(tr.x), y, label=tr.name or None, color=color,
                        linewidth=1.8, linestyle="--" if getattr(line, "dash", None) == "dash" else "-")
        if fig.layout.xaxis.tickvals is not None:
            vals = list(fig.layout.xaxis.tickvals)
            labels = list(fig.layout.xaxis.ticktext)
            stride = max(1, math.ceil(len(vals)/12))
            ax.set_xticks(vals[::stride], labels[::stride], rotation=25, ha="right")
        elif len(fig.data) and fig.data[0].type != "bar":
            ax.tick_params(axis="x", labelrotation=25)
        ax.set_xlabel(fig.layout.xaxis.title.text or "", fontsize=11)
        ax.set_ylabel(fig.layout.yaxis.title.text or "", fontsize=11)
        ax.tick_params(labelsize=10, colors="#385747")
        ax.grid(axis="y", alpha=.19)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        if len(fig.data) > 1:
            ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.19), ncol=min(5,len(fig.data)),
                      fontsize=10, frameon=False)
        canvas.tight_layout()
        stream = BytesIO()
        canvas.savefig(stream, format="png", bbox_inches="tight")
        stream.seek(0)
        return stream


def make_pdf(title, subtitle, table, *, notes=(), figure=None):
    """Return a complete PDF containing a chart, paginated table and source notes."""
    out = BytesIO()
    wide = len(table.columns) > 5
    doc = SimpleDocTemplate(out, pagesize=landscape(A4) if wide else A4,
                            leftMargin=35, rightMargin=35, topMargin=48, bottomMargin=42,
                            title=f"AgriSense LK | {title}", author="AgriSense LK")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ReportTitle", fontName="Helvetica-Bold", fontSize=23,
                              leading=28, textColor=INK, spaceAfter=8))
    styles.add(ParagraphStyle(name="ReportInfo", fontName="Helvetica", fontSize=10.5,
                              leading=15, textColor=MUTED, spaceAfter=10))
    styles.add(ParagraphStyle(name="TableHead", fontName="Helvetica-Bold", fontSize=9,
                              leading=11, textColor=colors.white))
    styles.add(ParagraphStyle(name="TableCell", fontName="Helvetica", fontSize=9,
                              leading=12, textColor=INK, splitLongWords=1, wordWrap="CJK"))
    styles.add(ParagraphStyle(name="ReportNote", fontName="Helvetica", fontSize=9,
                              leading=13, textColor=MUTED, spaceAfter=6))
    story = [Paragraph(escape(title), styles["ReportTitle"]),
             Paragraph(escape(subtitle), styles["ReportInfo"])]
    if figure is not None:
        plot = Image(chart_png(figure))
        factor = min(doc.width / plot.imageWidth, 400 / plot.imageHeight)
        plot.drawWidth = plot.imageWidth * factor
        plot.drawHeight = plot.imageHeight * factor
        story.extend([plot, Spacer(1, 14)])
    def cell(v, style):
        return Paragraph(escape(str(v)), styles[style])
    rows = [[cell(c, "TableHead") for c in table.columns]]
    for row in table.itertuples(index=False, name=None):
        rows.append([cell("—" if v is None or (isinstance(v, float) and math.isnan(v))
                          else f"{v:,.2f}" if isinstance(v,float) else v, "TableCell") for v in row])
    grid = LongTable(rows, colWidths=[doc.width / len(table.columns)] * len(table.columns),
                     repeatRows=1, splitByRow=1, hAlign="LEFT")
    grid.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), GREEN),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, PAPER]),
        ("VALIGN",(0,0),(-1,-1),"TOP"),
        ("TOPPADDING",(0,0),(-1,-1),8), ("BOTTOMPADDING",(0,0),(-1,-1),8),
        ("LINEBELOW",(0,-1),(-1,-1),.5,colors.HexColor("#dce7dc"))
    ]))
    story.extend([grid, Spacer(1, 15)])
    for note in notes:
        story.append(Paragraph(escape(note), styles["ReportNote"]))
    story.append(Paragraph("Source: Department of Census and Statistics (DCS), Sri Lanka. "
                           "Colombo District averages; nominal LKR per kilogram. "
                           "https://www.statistics.gov.lk/InflationAndPrices/StaticalInformation/RetailPrices",
                           styles["ReportNote"]))
    date = datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%d %b %Y, %H:%M SLST")
    def page(c, d):
        w,h = d.pagesize
        c.setFillColor(GREEN); c.rect(0, h-36, w, 36, stroke=0, fill=1)
        c.setFillColor(colors.white); c.setFont("Helvetica-Bold", 13); c.drawString(35,h-23,"AgriSense LK")
        c.setFont("Helvetica",9); c.drawRightString(w-35,h-23,"Vegetable price intelligence")
        c.setStrokeColor(colors.HexColor("#dce7dc")); c.line(35,31,w-35,31)
        c.setFillColor(MUTED); c.setFont("Helvetica",8)
        c.drawString(35,19,f"Generated {date} | Academic project")
        c.drawRightString(w-35,19,f"Page {d.page}")
    doc.build(story, onFirstPage=page, onLaterPages=page)
    return out.getvalue()
