"""Shared, theme-independent stylesheet using CSS variable switching."""
import streamlit as st

PALETTES = {
    "light": {
        "bg": "#f5f5fb", "card": "#ffffff", "card2": "#f9f8ff",
        "text": "#23213d", "muted": "#79768f", "line": "#e7e5f2",
        "accent": "#5947d9", "accent2": "#7c67ed", "sidebar": "#302a64",
        "sidebar2": "#211c4e", "chart": "#ffffff", "grid": "#e8e6f1",
        "green": "#18aa8c", "amber": "#efa44b", "blue": "#459bff",
        "switch_track_off": "#14121f", "switch_track_on": "#6954e8",
    },
    "dark": {
        "bg": "#121124", "card": "#211f38", "card2": "#292642",
        "text": "#f7f5ff", "muted": "#b5b0ce", "line": "#393550",
        "accent": "#a69aff", "accent2": "#c0a9ff", "sidebar": "#1a1738",
        "sidebar2": "#121029", "chart": "#211f38", "grid": "#3b3654",
        "green": "#42d3ad", "amber": "#ffbc68", "blue": "#7cb4ff",
        "switch_track_off": "#524c6e", "switch_track_on": "#8e7cff",
    },
}


def apply_dashboard_theme(theme: str) -> None:
    # Keep the stylesheet byte-for-byte stable; only the marker below changes on a theme switch.
    # This allows CSS transitions instead of swapping a whole stylesheet during Streamlit reruns.
    css = """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Outfit:wght@400;500;600;700;800&display=swap');
    :root {
      --app-bg: #f5f5fb; --card: #ffffff; --card2: #f9f8ff; --text: #23213d; --muted: #79768f; --line: #e7e5f2; --accent: #5947d9; --accent2: #7c67ed; --sidebar: #302a64; --sidebar2: #211c4e; --switch-track-off: #14121f; --switch-track-on: #6954e8;
      --sidebar-chevron: #352b73;
      --header-toggle-bg: #e9e6f6;
      --header-toggle-hover: #ded9f4;
    }
    .stApp:has(#xray-theme-marker[data-theme="dark"]) {
      --app-bg: #121124; --card: #211f38; --card2: #292642; --text: #f7f5ff; --muted: #b5b0ce; --line: #393550; --accent: #a69aff; --accent2: #c0a9ff; --sidebar: #1a1738; --sidebar2: #121029; --switch-track-off: #524c6e; --switch-track-on: #8e7cff;
      --sidebar-chevron: #efeaff;
      --header-toggle-bg: #292640;
      --header-toggle-hover: #35304f;
    }
    /* Transitions apply to existing DOM nodes; the user's reduced-motion setting is respected. */
    .stApp, .stApp [data-testid="stHeader"], .stApp [data-testid="stSidebar"],
    .stApp .stat-card, .stApp .stat-symbol, .stApp .detail-panel,
    .stApp .metric-mini, .stApp .note-strip, .stApp .batch-empty,
    .stApp .section-chip, .stApp .top-pill,
    .stApp .stTabs [data-baseweb="tab-list"],
    .stApp [data-testid="stFileUploaderDropzone"],
    .stApp [data-testid="stAlert"] {
      transition: background-color .32s ease, border-color .32s ease,
                  box-shadow .32s ease, color .32s ease;
    }
    .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label,
    .stApp .stat-value, .stApp .stat-footer, .stApp .topbar .crumb,
    .stApp .section-heading h2, .stApp .stTabs [data-baseweb="tab"] {
      transition: color .28s ease;
    }
    @media (prefers-reduced-motion: reduce) {
      .stApp, .stApp *, .stApp *::before, .stApp *::after {
        transition-duration: .01ms !important;
        animation-duration: .01ms !important;
      }
    }
    html, body, [class*="css"], .stApp {font-family: 'DM Sans',sans-serif;}
    .stApp {background:var(--app-bg); color:var(--text);}
    /* Streamlit's fixed top header overlays widgets when the content padding is too small.
       Reserve enough space so the theme switch remains fully visible at every page refresh. */
    .stApp .block-container {max-width:1500px; padding-top:5rem !important; padding-bottom:3.5rem;}
    [data-testid="stHeader"] {background:var(--app-bg)!important; border-bottom:1px solid var(--line);}
    [data-testid="stHeader"] button {color:var(--text);}
    /* The sidebar opener is rendered OUTSIDE the sidebar when it is collapsed.
       Streamlit can assign it a faint default foreground in light mode. */
    .stApp [data-testid="stSidebarCollapsedControl"],
    .stApp [data-testid="stSidebarCollapseButton"] {opacity:1!important;}
    .stApp [data-testid="stSidebarCollapsedControl"] button,
    .stApp [data-testid="stSidebarCollapseButton"] button,
    .stApp button[aria-label="Open sidebar"],
    .stApp button[aria-label="Close sidebar"],
    .stApp button[title="Open sidebar"],
    .stApp button[title="Close sidebar"] {
      color:var(--sidebar-chevron)!important;
      background-color:var(--header-toggle-bg)!important;
      opacity:1!important;
      border:1px solid var(--line)!important;
      border-radius:11px!important;
      transition:background-color .28s ease, color .28s ease, border-color .28s ease;
    }
    .stApp [data-testid="stSidebarCollapsedControl"] button:hover,
    .stApp [data-testid="stSidebarCollapseButton"] button:hover,
    .stApp button[aria-label="Open sidebar"]:hover,
    .stApp button[aria-label="Close sidebar"]:hover {
      background-color:var(--header-toggle-hover)!important;
    }
    .stApp [data-testid="stSidebarCollapsedControl"] button svg,
    .stApp [data-testid="stSidebarCollapseButton"] button svg,
    .stApp button[aria-label="Open sidebar"] svg,
    .stApp button[aria-label="Close sidebar"] svg {
      color:var(--sidebar-chevron)!important;
      stroke:var(--sidebar-chevron)!important;
      opacity:1!important;
      filter:none!important;
    }
    .stApp [data-testid="stSidebarCollapsedControl"] button svg path,
    .stApp [data-testid="stSidebarCollapseButton"] button svg path,
    .stApp button[aria-label="Open sidebar"] svg path,
    .stApp button[aria-label="Close sidebar"] svg path {
      stroke:var(--sidebar-chevron)!important;
      opacity:1!important;
    }
    /* Streamlit sometimes uses a button directly as the collapsed control. */
    .stApp [data-testid="stSidebarCollapsedControl"] > button {color:var(--sidebar-chevron)!important;}
    .stApp h1,.stApp h2,.stApp h3 {font-family:'Outfit','DM Sans',sans-serif; color:var(--text);}
    .stApp p,.stApp label {color:var(--text);}
    [data-testid="stSidebar"] {background:linear-gradient(165deg,var(--sidebar),var(--sidebar2)); border-right:1px solid rgba(255,255,255,.09);}
    [data-testid="stSidebar"] > div:first-child {padding-top:1.3rem;}
    /* Inside the violet sidebar, the collapse arrow remains white in both modes. */
    .stApp [data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button,
    .stApp [data-testid="stSidebar"] button[aria-label="Close sidebar"] {
      color:#f7f4ff!important; background:rgba(255,255,255,.13)!important;
      border-color:rgba(255,255,255,.18)!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] svg,
    .stApp [data-testid="stSidebar"] button[aria-label="Close sidebar"] svg,
    .stApp [data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] svg path {
      color:#f7f4ff!important; stroke:#f7f4ff!important;
    }
    [data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p,[data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] .stMarkdown {color:#f6f4ff;}
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {color:#e9e6ff; font-weight:600;}
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {color:#c0bcdd;}
    [data-testid="stSidebar"] hr {border-color:rgba(255,255,255,.18);}

    .stApp [data-testid="stVerticalBlockBorderWrapper"] > div {border-radius:16px;}
    .stApp [data-testid="stMain"] [data-baseweb="select"] > div,
    .stApp [data-testid="stMain"] [data-baseweb="input"] {
       border-radius:12px; background:var(--card2); color:var(--text);
       border-color:var(--line);
    }
    .stApp [data-testid="stMain"] [data-testid="stWidgetLabel"] p,
    .stApp [data-testid="stMain"] [data-baseweb="select"] input,
    .stApp [data-testid="stMain"] [data-baseweb="input"] input {color:var(--text);}
    .stApp [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] {
       background:var(--card2); border:1px dashed var(--line); border-radius:13px;
    }
    .stApp [data-testid="stDataFrame"] {border:1px solid var(--line);}
    .stApp .stTabs [data-baseweb="tab-list"] {
      background:var(--card); padding:7px; border-radius:16px;
      gap:5px; border:1px solid var(--line); box-shadow:0 3px 20px rgba(39,27,100,.03);
    }
    .stApp .stTabs [data-baseweb="tab"] {border-radius:12px; color:var(--muted); font-weight:700; padding:10px 16px;}
    .stApp .stTabs [aria-selected="true"] {background:var(--card2); color:var(--accent)!important;}
    .stApp .stTabs [data-baseweb="tab-highlight"] {background:var(--accent);}
    .stApp .stTabs [data-baseweb="tab-border"] {display:none;}
    .stApp .stButton > button[kind="primary"],
    .stApp .stDownloadButton > button {border-radius:12px; background:linear-gradient(110deg,#6550e1,#8065f6); border:none; color:#fff; font-weight:700;}
    .stApp .stDownloadButton > button:hover {background:linear-gradient(110deg,#4c35ce,#6b50de);color:#fff;}
    .stApp [data-testid="stDataFrame"] {border-radius:16px; overflow:hidden;}
    .stApp [data-testid="stImage"] img {border-radius:14px;}
    [data-testid="stAlert"] {border-radius:14px;}
    .brand-sidebar {display:flex; align-items:center; gap:11px; padding:0 0 13px; color:white;}
    .brand-logo {height:40px;width:40px;display:grid;place-items:center;border-radius:13px;
      background:linear-gradient(140deg,#b6a8ff,#7054f5);box-shadow:0 7px 25px rgba(110,78,240,.35);font:800 17px Outfit,sans-serif;}
    .brand-name {font:700 21px Outfit,sans-serif; letter-spacing:-.6px; line-height:1;}
    .brand-sub {color:#c6c0ee;font-size:10px;letter-spacing:2.3px;font-weight:700;margin-top:5px;}
    .sidebar-group {font-size:11px; letter-spacing:2px; font-weight:800; color:#c9c3f7!important; margin:21px 0 7px;}
    .sidebar-foot {background:rgba(255,255,255,.08);border-radius:14px;padding:13px 15px;margin-top:16px;
      color:#eae6ff;font-size:12px;line-height:1.65;border:1px solid rgba(255,255,255,.1);}
    .topbar {display:flex;align-items:center;justify-content:space-between;margin:2px 0 14px;}
    .topbar .eyebrow {font-size:11px;font-weight:800;letter-spacing:2.3px;color:var(--accent);}
    .topbar .crumb {font-size:12px;color:var(--muted);margin-top:4px;}
    .top-pill {display:inline-block;padding:8px 12px;background:var(--card);border:1px solid var(--line);
      color:var(--muted);border-radius:30px;font-size:11px;font-weight:800;}
    .hero {background:linear-gradient(112deg,#4432a8 0%,#6653d2 62%,#8f72f2 100%);border-radius:24px;
      padding:29px 32px 28px; color:#fff;display:flex;gap:20px;min-height:200px;position:relative;overflow:hidden;
      box-shadow:0 14px 40px rgba(72,48,176,.18);margin-bottom:23px;}
    .hero::before{content:'';position:absolute;width:380px;height:380px;right:-70px;top:-120px;border:1px solid rgba(255,255,255,.21);
      border-radius:50%;box-shadow:0 0 0 35px rgba(255,255,255,.045),0 0 0 80px rgba(255,255,255,.045);}
    .hero-copy {position:relative;z-index:2;flex:1;max-width:780px;}
    .hero-kicker {font-size:11px;letter-spacing:2.2px;font-weight:800;color:#d9d2ff;margin-bottom:12px;}
    .hero h1 {font-family:Outfit,sans-serif;color:#fff!important;font-size:clamp(25px,3vw,37px);line-height:1.15;
      font-weight:750;letter-spacing:-.8px;margin:0 0 11px;}
    .hero-desc {font-size:13px;line-height:1.7;color:#e7e3ff;max-width:620px;margin-bottom:14px;}
    .hero-tags span {display:inline-block;border:1px solid rgba(255,255,255,.23);background:rgba(255,255,255,.12);
      border-radius:30px;padding:6px 11px;color:#fff;font-size:10px;letter-spacing:.4px;font-weight:800;margin:0 7px 0 0;}
    .hero-visual {align-self:center;z-index:2;width:178px;height:148px;border:1px solid rgba(255,255,255,.24);
      border-radius:22px;box-shadow:0 10px 27px rgba(29,20,93,.25);background:rgba(17,10,76,.3);
      overflow:hidden;display:flex;align-items:center;justify-content:center;position:relative;}
    .hero-visual::before{content:'';position:absolute;inset:11px;border:1px dashed rgba(226,222,255,.3);border-radius:14px;}
    .hero-visual img {height:128px;width:128px;object-fit:contain;filter:drop-shadow(0 2px 12px rgba(255,255,255,.14));border-radius:8px;}
    .stats {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:15px;margin:3px 0 25px;}
    .stat-card {min-height:129px;background:var(--card);border:1px solid var(--line);border-radius:18px;
      padding:18px 18px 14px; box-shadow:0 6px 24px rgba(30,20,90,.035);position:relative;overflow:hidden;}
    .stat-card::before{content:'';position:absolute;left:0;top:0;bottom:0;width:4px;background:var(--stat-accent);}
    .stat-top {display:flex;align-items:center;justify-content:space-between;color:var(--muted);font-size:11px;font-weight:800;letter-spacing:.45px;gap:5px;}
    .stat-symbol {display:grid;place-items:center;border-radius:11px;color:var(--stat-accent);background:var(--card2);font-size:18px;width:32px;height:32px;}
    .stat-value {font-family:Outfit,sans-serif;font-size:25px;font-weight:750;color:var(--text);margin-top:11px;letter-spacing:-.4px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
    .stat-footer {color:var(--muted);font-size:11px;margin-top:3px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
    .section-heading {display:flex;justify-content:space-between;align-items:flex-start;gap:10px;margin:20px 0 11px;}
    .section-heading h2 {margin:0!important;font:700 22px Outfit,sans-serif!important;color:var(--text)!important;}
    .section-heading p {margin:4px 0 0;color:var(--muted);font-size:12px;}
    .section-chip {border-radius:30px;color:var(--accent);background:var(--card2);border:1px solid var(--line);
      padding:8px 12px;font-size:11px;font-weight:800;white-space:nowrap;}
    .detail-panel {background:var(--card);border:1px solid var(--line);border-radius:17px;padding:17px 17px 8px;margin:6px 0;}
    .detail-panel .detail-eyebrow{font-size:11px;letter-spacing:1.5px;font-weight:800;color:var(--accent);margin-bottom:7px;}
    .detail-panel .detail-title{font-size:19px;font-weight:800;color:var(--text);font-family:Outfit,sans-serif;margin-bottom:7px;}
    .detail-panel .detail-copy{font-size:12px;line-height:1.65;color:var(--muted);}
    .metric-pair {display:grid;grid-template-columns:1fr 1fr;gap:9px;margin-top:15px;}
    .metric-mini {border-radius:12px;background:var(--card2);padding:11px;min-width:0;}
    .metric-mini span{display:block;color:var(--muted);font-size:10px;font-weight:700;}
    .metric-mini b{font-size:17px;color:var(--text);font-family:Outfit,sans-serif;}
    .note-strip {background:var(--card2);border:1px solid var(--line);padding:12px 15px;border-radius:13px;
      color:var(--muted);font-size:12px;line-height:1.65;margin:13px 0 17px;}
    .gallery-label{font-size:11px;font-weight:800;color:var(--muted);text-transform:uppercase;letter-spacing:.8px;margin:15px 0 8px;}
    .small-foot {font-size:11px;color:var(--muted);margin-top:20px;text-align:center;line-height:1.6;}
    /* =========================================================
       SIDEBAR UNIVERSAL THEME (Consistent High Contrast in Light & Dark)
       ========================================================= */
    /* General text in sidebar */
    .stApp [data-testid="stSidebar"] h1,
    .stApp [data-testid="stSidebar"] h2,
    .stApp [data-testid="stSidebar"] h3,
    .stApp [data-testid="stSidebar"] p,
    .stApp [data-testid="stSidebar"] label,
    .stApp [data-testid="stSidebar"] span,
    .stApp [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    .stApp [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] span {
      color:#f7f5ff;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
    .stApp [data-testid="stSidebar"] [data-testid="stWidgetLabel"] label,
    .stApp [data-testid="stSidebar"] [data-testid="stRadio"] label p,
    .stApp [data-testid="stSidebar"] [data-testid="stSelectbox"] label p,
    .stApp [data-testid="stSidebar"] [data-testid="stSlider"] label p,
    .stApp [data-testid="stSidebar"] [data-testid="stNumberInput"] label p,
    .stApp [data-testid="stSidebar"] [data-testid="stFileUploader"] label p {
      color:#ffffff!important; -webkit-text-fill-color:#ffffff!important;
      opacity:1!important; font-weight:650!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
    .stApp [data-testid="stSidebar"] small {
      color:#d1ccf0!important; -webkit-text-fill-color:#d1ccf0!important; opacity:1!important;
    }

    /* Selectbox in sidebar */
    .stApp [data-testid="stSidebar"] [data-baseweb="select"] > div {
      background:rgba(255,255,255,.12)!important;
      border:1px solid rgba(255,255,255,.26)!important;
      border-radius:12px!important;
      color:#ffffff!important;
    }
    .stApp [data-testid="stSidebar"] [data-baseweb="select"] span,
    .stApp [data-testid="stSidebar"] [data-baseweb="select"] input {
      color:#ffffff!important; -webkit-text-fill-color:#ffffff!important;
    }
    .stApp [data-testid="stSidebar"] [data-baseweb="select"] svg {
      color:#ffffff!important; fill:#ffffff!important;
    }

    /* Number Input (Random Seed) in sidebar - fixes invisible input text bug */
    .stApp [data-testid="stSidebar"] [data-testid="stNumberInput"] [data-testid="stNumberInputContainer"] {
      background:rgba(255,255,255,.12)!important;
      background-color:rgba(255,255,255,.12)!important;
      border:1px solid rgba(255,255,255,.26)!important;
      border-radius:12px!important;
      overflow:hidden!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stNumberInput"] [data-baseweb="input"],
    .stApp [data-testid="stSidebar"] [data-testid="stNumberInput"] [data-baseweb="input"] > div,
    .stApp [data-testid="stSidebar"] [data-testid="stNumberInput"] [data-baseweb="base-input"] {
      background:transparent!important;
      background-color:transparent!important;
      border:none!important;
      box-shadow:none!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stNumberInput"] input,
    .stApp [data-testid="stSidebar"] [data-testid="stNumberInputField"] {
      background:transparent!important;
      background-color:transparent!important;
      color:#ffffff!important;
      -webkit-text-fill-color:#ffffff!important;
      font-weight:700!important;
      font-size:14px!important;
      padding-left:12px!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stNumberInput"] button {
      background:rgba(255,255,255,.12)!important;
      color:#ffffff!important;
      border:none!important;
      border-left:1px solid rgba(255,255,255,.18)!important;
      width:36px!important;
      transition:background-color .15s ease!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stNumberInput"] button:hover {
      background:rgba(255,255,255,.25)!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stNumberInput"] button svg,
    .stApp [data-testid="stSidebar"] [data-testid="stNumberInput"] button svg path {
      color:#ffffff!important;
      fill:#ffffff!important;
      stroke:#ffffff!important;
    }

    /* Expanders in sidebar (Median Filter, Bilateral Filter, CLAHE) - fixes invisible header bug */
    .stApp [data-testid="stSidebar"] [data-testid="stExpander"] {
      border:1px solid rgba(255,255,255,.20)!important;
      background:rgba(255,255,255,.05)!important;
      border-radius:14px!important;
      overflow:hidden!important;
      margin-bottom:11px!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stExpander"] summary {
      background:rgba(255,255,255,.08)!important;
      color:#ffffff!important;
      -webkit-text-fill-color:#ffffff!important;
      border-radius:13px!important;
      padding:11px 14px!important;
      transition:background-color .2s ease!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stExpander"] summary:hover {
      background:rgba(255,255,255,.16)!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stExpander"] details[open] > summary,
    .stApp [data-testid="stSidebar"] [data-testid="stExpander"] summary[aria-expanded="true"] {
      background:rgba(255,255,255,.14)!important;
      border-bottom:1px solid rgba(255,255,255,.15)!important;
      border-bottom-left-radius:0!important;
      border-bottom-right-radius:0!important;
      color:#ffffff!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stExpander"] summary :is(p, span, div) {
      color:#ffffff!important;
      -webkit-text-fill-color:#ffffff!important;
      font-weight:700!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stExpander"] summary [data-testid="stIconMaterial"],
    .stApp [data-testid="stSidebar"] [data-testid="stExpander"] summary svg {
      color:#d8d0ff!important;
      fill:#d8d0ff!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stExpanderDetails"] {
      background:transparent!important;
      border-top:1px solid rgba(255,255,255,.12)!important;
      padding:14px 14px 16px!important;
    }

    /* Sliders and Select Sliders in sidebar */
    .stApp [data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stThumbValue"] {
      color:#f7f5ff!important;
      -webkit-text-fill-color:#f7f5ff!important;
      font-weight:700!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stTickBarMin"],
    .stApp [data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stTickBarMax"],
    .stApp [data-testid="stSidebar"] [data-testid="stSlider"] [data-testid^="stSliderTickBar"],
    .stApp [data-testid="stSidebar"] [data-testid="stSlider"] div[data-testid="stMarkdownContainer"] p {
      color:#cfc8f7!important;
      -webkit-text-fill-color:#cfc8f7!important;
    }

    /* File uploader in sidebar */
    .stApp [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
      background:rgba(255,255,255,.10)!important;
      border:1px dashed rgba(225,218,255,.45)!important;
      border-radius:13px!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button,
    .stApp [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] [data-testid^="stBaseButton"] {
      background:#7058e5!important; border:1px solid #b3a5ff!important;
      color:#ffffff!important; -webkit-text-fill-color:#ffffff!important;
      opacity:1!important; font-weight:750!important;
      border-radius:10px!important; box-shadow:0 2px 10px rgba(0,0,0,.12)!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button *,
    .stApp [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] [data-testid^="stBaseButton"] * {
      color:#ffffff!important; -webkit-text-fill-color:#ffffff!important;
      fill:currentColor!important; opacity:1!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button:hover {
      background:#6042cb!important;border-color:#d6ceff!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] :is(span,small,p,div),
    .stApp [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] small {
      color:#eeebff!important; -webkit-text-fill-color:#eeebff!important; opacity:1!important;
    }
    /* LIGHT/DARK SWITCH V3: a styled, native Streamlit button with a persistent, high-contrast track.
       Unlike the BaseWeb toggle, the pseudo-elements are stable across Streamlit versions. */
    .stApp .st-key-theme_toggle_control button,
    .stApp .st-key-theme_toggle_control button[kind="secondary"] {
      position:relative!important; display:flex!important; align-items:center!important;
      justify-content:flex-start!important; width:100%!important; min-width:168px!important;
      height:43px!important; padding:9px 12px 9px 58px!important;
      border-radius:999px!important; background:var(--card)!important;
      border:1px solid var(--line)!important;
      color:var(--text)!important; -webkit-text-fill-color:var(--text)!important;
      font-size:12px!important; font-weight:750!important; line-height:1.25!important;
      box-shadow:0 3px 16px rgba(30,20,90,.045)!important;
      transition:background-color .32s ease, border-color .32s ease, color .28s ease;
      cursor:pointer!important;
    }
    .stApp .st-key-theme_toggle_control button:hover {
      border-color:var(--accent)!important; background:var(--card2)!important;
    }
    .stApp .st-key-theme_toggle_control button:focus-visible {
      outline:3px solid var(--accent)!important;outline-offset:2px!important;
    }
    .stApp .st-key-theme_toggle_control button :is(p,span,div) {
      color:var(--text)!important;-webkit-text-fill-color:var(--text)!important;
      font-weight:750!important;
    }
    .stApp .st-key-theme_toggle_control button::before {
      content:""!important;position:absolute!important;left:13px!important;top:50%!important;
      transform:translateY(-50%)!important;width:36px!important;height:21px!important;
      border-radius:999px!important;background:var(--switch-track-off)!important;
      border:1px solid rgba(255,255,255,.20)!important;
      box-shadow:inset 0 1px 2px rgba(0,0,0,.15),0 0 0 1px var(--line)!important;
      opacity:1!important; transition:background-color .32s ease!important;
    }
    .stApp .st-key-theme_toggle_control button::after {
      content:""!important;position:absolute!important;top:50%!important;
      left:17px!important;transform:translateY(-50%)!important;
      width:15px!important;height:15px!important;border-radius:50%!important;
      background:#ffffff!important;box-shadow:0 1px 3px rgba(0,0,0,.25)!important;
      transition:left .32s cubic-bezier(.2,.8,.2,1)!important;
    }
    .stApp:has(#xray-theme-marker[data-theme="dark"]) .st-key-theme_toggle_control button::before {
      background:var(--switch-track-on)!important;
      border-color:#c7baff!important;
    }
    .stApp:has(#xray-theme-marker[data-theme="dark"]) .st-key-theme_toggle_control button::after {left:31px!important;}

    /* File uploader: force contrast on every Streamlit upload control, including Batch Uji. */
    .stApp [data-testid="stFileUploaderDropzone"] {
      background:var(--card2)!important;border:1px dashed var(--line)!important;
      border-radius:14px!important;
    }
    .stApp [data-testid="stFileUploaderDropzone"] button,
    .stApp [data-testid="stFileUploaderDropzone"] [data-testid^="stBaseButton"] {
      background:#6550df!important; background-image:none!important;
      border:1px solid #6550df!important; border-radius:10px!important;
      color:#ffffff!important; -webkit-text-fill-color:#ffffff!important;
      opacity:1!important; font-weight:750!important;
      box-shadow:0 3px 10px rgba(69,50,147,.18)!important;
    }
    .stApp [data-testid="stFileUploaderDropzone"] button :is(p,span,div),
    .stApp [data-testid="stFileUploaderDropzone"] [data-testid^="stBaseButton"] :is(p,span,div) {
      color:#ffffff!important;-webkit-text-fill-color:#ffffff!important;
      opacity:1!important;
    }
    .stApp [data-testid="stFileUploaderDropzone"] button svg,
    .stApp [data-testid="stFileUploaderDropzone"] [data-testid^="stBaseButton"] svg {
      color:#ffffff!important;stroke:#ffffff!important;
    }
    .stApp [data-testid="stFileUploaderDropzone"] button:hover {
      background:#5236c3!important;border-color:#5236c3!important;
    }
    .stApp [data-testid="stFileUploaderDropzoneInstructions"] :is(span,small,p,div),
    .stApp [data-testid="stFileUploaderDropzone"] small {
      color:var(--muted)!important;-webkit-text-fill-color:var(--muted)!important;
      opacity:1!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] :is(span,small,p,div),
    .stApp [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] small {
      color:#eeebff!important;-webkit-text-fill-color:#eeebff!important;
    }
    /* Ensure all status-message text remains readable even when Streamlit defaults differ. */
    .stApp [data-testid="stAlert"] {
      background:var(--card2)!important;border:1px solid var(--line)!important;
      color:var(--text)!important;
    }
    .stApp [data-testid="stAlert"] :is(p,span,div) {
      color:var(--text)!important;-webkit-text-fill-color:var(--text)!important;
    }
    .batch-empty {
      display:flex;align-items:center;gap:12px;padding:18px 20px;margin:10px 0 17px;
      border:1px solid var(--line);border-left:4px solid var(--accent);
      border-radius:13px;background:var(--card2);color:var(--text)!important;
      font-size:13px;font-weight:600;line-height:1.6;
    }
    .batch-empty .batch-empty-icon {
      display:grid;place-items:center;flex:0 0 auto;border-radius:50%;
      color:var(--accent)!important;background:var(--card);width:29px;height:29px;
      font-size:16px;font-weight:800;
    }
    .batch-empty span {color:var(--text)!important;-webkit-text-fill-color:var(--text)!important;}
    @media(max-width:1000px){.stats{grid-template-columns:repeat(2,minmax(0,1fr));}.hero-visual{width:135px;height:128px;}.hero-visual img{width:105px;height:105px}}
    @media(max-width:650px){.stApp .block-container{padding-top:4.75rem!important;}
      .topbar .crumb{font-size:10px;line-height:1.4;}
      .stApp .st-key-theme_toggle_control button{min-width:145px!important;font-size:11px!important;}
      .stats{grid-template-columns:1fr 1fr;gap:9px;}.stat-card{padding:12px;min-height:112px;}.stat-value{font-size:19px;}
      .hero{padding:23px 19px;}.hero-visual{display:none;}.block-container{padding-left:1rem;padding-right:1rem;}.top-pill{display:none;}}
    /* Contrast-safe sidebar controls: light input surfaces always use DARK foreground. */
    .stApp [data-testid="stSidebar"] [data-baseweb="select"] > div,
    .stApp [data-testid="stSidebar"] [role="combobox"] {
      background:#f7f6fd!important; color:#211b40!important;
      -webkit-text-fill-color:#211b40!important;
    }
    .stApp [data-testid="stSidebar"] [data-baseweb="select"] :is(div,span,input),
    .stApp [data-testid="stSidebar"] [role="combobox"] :is(div,span,input) {
      color:#211b40!important;-webkit-text-fill-color:#211b40!important;
    }
    .stApp [data-testid="stSidebar"] [data-baseweb="select"] svg {
      color:#211b40!important; fill:currentColor!important;
    }
    .stApp [data-testid="stSidebar"] label,
    .stApp [data-testid="stSidebar"] [data-testid="stWidgetLabel"] {
      color:#fff!important;-webkit-text-fill-color:#fff!important;
    }
    /* Collapsed sidebar arrow across current and legacy Streamlit icon containers. */
    .stApp [data-testid="collapsedControl"] button,
    .stApp [data-testid="stSidebarCollapsedControl"] button,
    .stApp [data-testid="stSidebarCollapseButton"] button,
    .stApp button[kind="header"] {
      background:var(--header-toggle-bg)!important;color:var(--sidebar-chevron)!important;
    }
    .stApp [data-testid="collapsedControl"] svg,
    .stApp [data-testid="collapsedControl"] span,
    .stApp [data-testid="stSidebarCollapsedControl"] svg,
    .stApp [data-testid="stSidebarCollapsedControl"] span,
    .stApp [data-testid="stSidebarCollapseButton"] svg,
    .stApp [data-testid="stSidebarCollapseButton"] span,
    .stApp button[kind="header"] svg {
      color:var(--sidebar-chevron)!important;stroke:var(--sidebar-chevron)!important;
      -webkit-text-fill-color:var(--sidebar-chevron)!important;
    }
    .stApp [data-testid="stFileUploaderDropzone"] button,
    .stApp [data-testid="stFileUploaderDropzone"] [data-testid="baseButton-secondary"] {
      background:#5b49d8!important;border-color:#5b49d8!important;
      color:#fff!important;-webkit-text-fill-color:#fff!important;
    }
    .stApp [data-testid="stFileUploaderDropzone"] button :is(span,div,svg) {
      color:#fff!important;-webkit-text-fill-color:#fff!important;
    }
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)
    st.markdown(
        f'<span id="xray-theme-marker" data-theme="{theme}" '
        'style="display:none" aria-hidden="true"></span>',
        unsafe_allow_html=True,
    )

