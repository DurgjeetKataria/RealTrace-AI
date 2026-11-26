import html as htmllib
import io
import os
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date

import matplotlib.pyplot as plt
import streamlit as st
from huggingface_hub import hf_hub_download
from PIL import Image

sys.path.append(os.path.abspath("."))

from src.inference.analyze_image import analyze_image
from src.reporting.report_generator import generate_report


_cfg_path = os.path.join(".streamlit", "config.toml")
if not os.path.exists(_cfg_path):
    try:
        os.makedirs(".streamlit", exist_ok=True)
        with open(_cfg_path, "w", encoding="utf-8") as _f:
            _f.write('[theme]\nbase = "light"\nprimaryColor = "#111111"\nbackgroundColor = "#efede9"\n'
                     'secondaryBackgroundColor = "#f8f7f4"\ntextColor = "#111111"\n')
    except OSError:
        pass

st.set_page_config(
    page_title="RealTrace AI | Forensic Verification",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

HF_REPO_ID = "Durgjeet/RealTrace-AI"

MODEL_OPTIONS = {
    "Baseline CNN": "baseline_best.pt",
    "ResNet18": "resnet18_best.pt",
    "EfficientNet-B0 Original": "efficientnet_b0_best.pt",
    "EfficientNet-B0 Generalized": "efficientnet_b0_generalized.pt",
    "EfficientNet-B0 Robust (Recommended)": "efficientnet_b0_robust.pt",
}

PIPELINE = [
    "Visual classification",
    "Confidence analysis",
    "Grad-CAM explanation",
    "FFT analysis",
    "DCT analysis",
    "Forensic report",
]

PORTAL_URL = "https://cybercrime.gov.in"
HELPLINE = "1930"

NEWS_TOPICS = {
    "Deepfake crimes": "deepfake India",
    "Digital arrest scams": "digital arrest scam India",
    "Voice-cloning fraud": "AI voice cloning scam India",
    "Sextortion & morphed images": "morphed images sextortion cybercrime India",
    "Cyber law & government action": "deepfake law India MeitY cyber crime",
}

THREATS = [
    ("🎭", "Face-swap deepfakes", "A person's face is mapped onto another video, used for blackmail, fake endorsements or political misinformation."),
    ("🎙️", "Voice cloning", "A few seconds of audio can clone a voice. Scammers pose as a relative or officer in distress and demand urgent money."),
    ("📞", "Digital arrest scams", "Fraudsters on video calls pose as police/CBI/customs and 'arrest' victims digitally. No agency does this."),
    ("🖼️", "Morphed & synthetic images", "Photos from social media are altered into explicit or defamatory images to extort or harass."),
    ("💼", "Fake CEO / KYC fraud", "Synthetic video or documents are used to pass video-KYC or to trick employees into transferring funds."),
    ("📰", "Fake news & election media", "Fabricated clips of public figures spread quickly and are hard to retract once viral."),
]

PREVENTION = {
    "🔐 Protect your digital footprint": [
        "Set social media accounts to private and limit who can see or download your photos and videos.",
        "Avoid posting high-resolution face close-ups and clear voice recordings publicly.",
        "Turn on two-factor authentication on email, banking and social accounts.",
        "Search your name and photos periodically (reverse image search) to spot misuse early.",
    ],
    "🕵️ Spot a deepfake": [
        "Unnatural blinking, mismatched lip-sync, odd skin texture or flickering around the face and hairline.",
        "Inconsistent lighting, shadows or reflections in the eyes and glasses.",
        "Audio that sounds flat, robotic or has odd pauses; background noise that abruptly changes.",
        "Verify the source: look for the same content from trusted news outlets or official accounts.",
        "Use a detector such as RealTrace AI as one signal, never as the only proof.",
    ],
    "📵 Don't fall for the scam": [
        "No police, CBI, ED, TRAI or customs officer will arrest you or demand money over a video/voice call.",
        "If a relative asks for urgent money, hang up and call them back on their known number; agree a family code word.",
        "Never share OTPs, UPI PINs, card details or screen-share access with callers.",
        "Do not click on links in unexpected messages. Pause: urgency and secrecy are red flags.",
        "Don't pay anyone who threatens to leak images. Payment rarely stops the blackmail.",
    ],
    "🚨 If you are targeted": [
        "Stay calm. Do not delete chats, calls, profiles or transaction records. They are evidence.",
        "Take screenshots with URL, username, date and time; save the original file/links.",
        "Financial fraud: call 1930 immediately, ideally within the first hours, so that funds can be frozen.",
        "Report on cybercrime.gov.in and to the platform (Instagram, WhatsApp, YouTube etc.) for takedown.",
        "Intimate images: use StopNCII.org to hash and block the images from spreading on participating platforms.",
        "Seek support from family or friends; the shame belongs to the offender, not to you.",
    ],
}

CRIME_TYPES = [
    "Deepfake / AI-generated video or image of me",
    "Morphed / fake obscene images or sextortion",
    "Voice-cloning or impersonation scam",
    "Digital arrest / fake officer call",
    "Online financial fraud (UPI, card, bank)",
    "Fake social-media profile / impersonation",
    "Cyberbullying, harassment or stalking",
    "Other cybercrime",
]

INDIAN_STATES = [
    "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh", "Goa", "Gujarat",
    "Haryana", "Himachal Pradesh", "Jharkhand", "Karnataka", "Kerala", "Madhya Pradesh",
    "Maharashtra", "Manipur", "Meghalaya", "Mizoram", "Nagaland", "Odisha", "Punjab",
    "Rajasthan", "Sikkim", "Tamil Nadu", "Telangana", "Tripura", "Uttar Pradesh", "Uttarakhand",
    "West Bengal", "Delhi", "Jammu & Kashmir", "Ladakh", "Chandigarh", "Puducherry",
    "Andaman & Nicobar Islands", "Dadra & Nagar Haveli and Daman & Diu", "Lakshadweep",
]

PROCEDURE = [
    ("Open the portal", f"Visit {PORTAL_URL} and choose 'Report Other Cyber Crime' (or 'Report Women/Child Related Crime' where applicable)."),
    ("Choose report type", "Women/child-related crimes can be reported anonymously. Other crimes need you to register."),
    ("Register / log in", "Enter your name, mobile number and email. Verify with the OTP sent to your phone."),
    ("Fill in incident details", "Select category, date, place, platform, and describe what happened in chronological order."),
    ("Add suspect details", "Provide any URLs, social-media handles, phone numbers, UPI IDs, bank accounts or emails you have."),
    ("Upload evidence", "Attach screenshots, call logs, chat exports, images or videos and transaction proofs."),
    ("Submit & save acknowledgement", "Note the acknowledgement number and use it to track your complaint under 'Report & Track'."),
    ("Follow up", "The complaint is routed to the concerned State/UT cyber cell. Visit them in person if asked, and keep evidence safe."),
]

EVIDENCE = [
    "Screenshots showing profile URL, username and date/time",
    "Original image / video / audio file (not only a forwarded copy)",
    "Chat exports (WhatsApp, Telegram, Instagram DMs)",
    "Phone numbers, UPI IDs, bank account numbers, email IDs of the offender",
    "Transaction receipts / bank statements (for financial fraud)",
    "Call logs and recordings (where lawful)",
    "RealTrace AI forensic PDF report (supporting information only)",
]

CONTACTS = [
    ("National Cyber Crime Reporting Portal", PORTAL_URL, "Official I4C (MHA) portal to file complaints online"),
    ("Cyber Crime Helpline", "Dial 1930", "Financial fraud: report immediately for fund freezing"),
    ("Emergency (Police)", "Dial 112", "Immediate danger or threat to life"),
    ("Women Helpline", "Dial 181", "Support for women in distress"),
    ("Child Helpline (CHILDLINE)", "Dial 1098", "For crimes involving minors"),
    ("CERT-In", "incident@cert-in.org.in", "Report cyber security incidents"),
    ("Sanchar Saathi (DoT)", "https://sancharsaathi.gov.in", "Report fraud calls/SMS and lost phones"),
    ("StopNCII.org", "https://stopncii.org", "Block spread of intimate images"),
]

LAWS = [
    ("IT Act 2000, Sec 66C / 66D", "Identity theft and cheating by personation using computer resources"),
    ("IT Act 2000, Sec 66E", "Violation of privacy (capturing/publishing private images)"),
    ("IT Act 2000, Sec 67 / 67A / 67B", "Publishing obscene or sexually explicit material (67B: involving children)"),
    ("Bharatiya Nyaya Sanhita, 2023", "Provisions on cheating, personation, forgery, defamation and extortion may also apply"),
]


@st.cache_resource
def get_checkpoint(filename: str) -> str:
    return hf_hub_download(repo_id=HF_REPO_ID, filename=filename)


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_news(query: str, limit: int = 8):
    """Live headlines from Google News RSS. Returns (items, error)."""
    url = (
        "https://news.google.com/rss/search?q="
        + urllib.parse.quote(query + " when:30d")
        + "&hl=en-IN&gl=IN&ceid=IN:en"
    )
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 RealTraceAI"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            root = ET.fromstring(resp.read())
        items = []
        for it in root.iter("item"):
            items.append(
                {
                    "title": (it.findtext("title") or "").strip(),
                    "link": (it.findtext("link") or "").strip(),
                    "date": (it.findtext("pubDate") or "")[:16],
                    "source": (it.findtext("source") or "News").strip(),
                }
            )
            if len(items) >= limit:
                break
        return items, None
    except Exception as exc:  # network blocked, timeout, parse error
        return [], str(exc)


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Doto:wght@400;700;900&family=JetBrains+Mono:wght@400;500&display=swap');
:root{--bg:#efede9;--card:#f8f7f4;--ink:#111;--mut:#8a867e;--line:#dcd8d0;--acc:#ee5a2b;--ok:#1a8f5c;--bad:#d6403a;}
html,body,.stApp{font-family:'Inter',sans-serif;color:var(--ink);}
.stApp{background:var(--bg);}
[data-testid="stHeader"]{background:transparent;}
.block-container{max-width:1180px;padding:1.2rem 2rem 4rem;}
h1,h2,h3,h4{color:var(--ink)!important;letter-spacing:-.03em;font-weight:500!important;}
.stMarkdown p,label,.stCaption{color:var(--mut);}
a{color:var(--ink)!important;font-weight:600;text-decoration:none;} a:hover{text-decoration:underline;}
.dm{font-family:'Doto',monospace;font-weight:900;letter-spacing:.02em;color:#111;line-height:1;margin:0;}

/* nav + hero */
.nav{display:flex;align-items:center;justify-content:space-between;padding:.2rem 0 1rem;border-bottom:1px solid var(--line);}
.brand{display:flex;align-items:center;gap:10px;font-weight:600;font-size:1.05rem;color:var(--ink);}
.logo{width:28px;height:28px;border-radius:8px;background:#111;color:#fff;display:grid;place-items:center;font-family:'Doto',monospace;font-weight:900;font-size:1rem;}
.navr{display:flex;align-items:center;gap:20px;font-size:.82rem;color:var(--mut);}
.btn{display:inline-flex;align-items:center;gap:8px;padding:.62rem 1.15rem;border-radius:12px;font-size:.82rem;font-weight:600;border:1px solid #111;text-decoration:none!important;}
.btn.dark{background:#111;color:#fff!important;}
.btn.acc{background:var(--acc);color:#fff!important;box-shadow:inset 0 0 0 2px rgba(255,255,255,.28);}
.btn.light{background:#fff;color:#111!important;border-color:var(--line);}
.hero{text-align:center;padding:2.4rem 0 .6rem;}
.hero .dm{font-size:clamp(2.1rem,6vw,4.2rem);}
.hero svg{width:100%;max-width:1000px;height:auto;margin:1rem auto;display:block;}
.hero .sub{color:var(--mut);font-size:.9rem;max-width:440px;margin:1.2rem auto 1.5rem;line-height:1.65;}
.ctas{display:flex;gap:12px;justify-content:center;flex-wrap:wrap;}

/* stats + intro */
.stats{display:grid;grid-template-columns:repeat(3,1fr);background:var(--card);border:1px solid var(--line);border-radius:22px;margin:2.6rem 0 1rem;overflow:hidden;}
.stat{padding:1.3rem 1.5rem;border-right:1px solid var(--line);}
.stat:last-child{border-right:0;}
.stat .k{font-family:'JetBrains Mono',monospace;font-size:.68rem;letter-spacing:.1em;text-transform:uppercase;color:var(--ink);}
.stat .dm{font-size:2.8rem;margin:1.6rem 0 .6rem;}
.stat small{color:var(--mut);font-size:.8rem;}
.intro{display:grid;grid-template-columns:1.1fr 1fr;gap:2rem;align-items:center;padding:3rem 0 1rem;}
.intro h2{font-size:clamp(1.8rem,3.4vw,2.8rem)!important;line-height:1.12;font-weight:400!important;margin:0 0 .4rem!important;}
.intro h2 span{color:#aaa69d;}
.intro p{color:var(--mut);max-width:380px;line-height:1.65;font-size:.88rem;margin:1.2rem 0 1.4rem;}
.dots{height:300px;opacity:.75;background-image:radial-gradient(#2a2926 1.3px,transparent 1.8px);background-size:9px 9px;
  -webkit-mask-image:radial-gradient(ellipse 45% 55% at 32% 42%,#000 55%,transparent 72%),radial-gradient(ellipse 38% 42% at 72% 66%,#000 50%,transparent 70%);
  mask-image:radial-gradient(ellipse 45% 55% at 32% 42%,#000 55%,transparent 72%),radial-gradient(ellipse 38% 42% at 72% 66%,#000 50%,transparent 70%);}

/* sections + cards */
.sec{margin:3rem 0 1.2rem;text-align:left;}
.sec .chip{font-family:'JetBrains Mono',monospace;font-size:.68rem;letter-spacing:.12em;text-transform:uppercase;color:var(--mut);}
.sec h2{font-size:1.9rem!important;margin:.5rem 0 .2rem!important;}
.sec p{color:var(--mut);font-size:.88rem;margin:0;}
[data-testid="stVerticalBlockBorderWrapper"]{background:var(--card);border:1px solid var(--line)!important;border-radius:20px!important;box-shadow:none;}
.ct{font-weight:600;font-size:1rem;margin-bottom:.2rem;color:var(--ink);}
.cc{color:var(--mut);font-size:.85rem;line-height:1.55;margin-bottom:.6rem;}
.metric{background:var(--card);border:1px solid var(--line);border-radius:18px;padding:1rem 1.2rem;min-height:98px;margin-bottom:.8rem;}
.ml{font-family:'JetBrains Mono',monospace;color:var(--mut);font-size:.66rem;text-transform:uppercase;letter-spacing:.1em;}
.mv{font-size:1.4rem;font-weight:600;margin-top:.5rem;overflow-wrap:anywhere;color:var(--ink);}
.real{color:var(--ok)!important;} .generated{color:var(--bad)!important;}
.pill{display:inline-block;margin-top:.5rem;padding:4px 11px;border-radius:999px;font-size:.72rem;font-weight:600;border:1px solid var(--line);background:#fff;}
.ggrid{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin:.4rem 0 1rem;}
.gcard{position:relative;background:var(--card);border:1px solid var(--line);border-radius:20px;padding:1.3rem 1.3rem 4.2rem;min-height:230px;transition:all .2s;}
.gcard:hover{background:#fff;transform:translateY(-3px);box-shadow:0 18px 34px -24px rgba(0,0,0,.35);}
.gcard .gn{font-family:'Doto',monospace;font-weight:900;font-size:1.3rem;margin-bottom:1.8rem;color:#111;}
.gcard h4{font-size:1.2rem;margin:0 0 .5rem;font-weight:500!important;line-height:1.25;}
.gcard p{font-size:.8rem;line-height:1.55;color:var(--mut);margin:0;}
.gcard a.go{position:absolute;left:1.3rem;bottom:1.2rem;width:34px;height:34px;border-radius:50%;background:#111;color:#fff!important;
  display:grid;place-items:center;text-decoration:none!important;transition:transform .2s;}
.gcard a.go:hover{transform:scale(1.12) translateX(2px);}
.news{display:block;background:var(--card);border:1px solid var(--line);border-radius:16px;padding:.95rem 1.2rem;margin-bottom:.7rem;transition:all .15s;}
.news:hover{background:#fff;border-color:#111;text-decoration:none!important;}
.news .nt{font-weight:500;font-size:.95rem;line-height:1.4;}
.news .nm{font-family:'JetBrains Mono',monospace;font-size:.7rem;color:var(--mut);margin-top:.4rem;}
.contact{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:.8rem 1rem;margin-bottom:.6rem;}
.contact b{font-size:.9rem;} .contact .v{font-weight:600;font-size:.88rem;} .contact .d{color:var(--mut);font-size:.78rem;}
.proc{display:flex;gap:14px;align-items:flex-start;background:var(--card);border:1px solid var(--line);border-radius:16px;padding:.9rem 1.1rem;margin-bottom:.6rem;}
.proc .n{flex:0 0 32px;height:32px;border-radius:50%;display:grid;place-items:center;background:#111;color:#fff;font-family:'Doto',monospace;font-weight:900;}
.proc b{font-weight:600;} .proc span{display:block;color:var(--mut);font-size:.84rem;line-height:1.5;margin-top:2px;}
.disclaimer{border:1px solid var(--line);background:var(--card);border-radius:16px;padding:1rem 1.2rem;color:var(--mut);font-size:.85rem;line-height:1.65;margin-top:2rem;}
.footer{border-top:1px solid var(--line);margin-top:3rem;padding-top:1rem;text-align:center;color:var(--mut);font-size:.75rem;}

/* sidebar */
[data-testid="stSidebar"]{background:#f6f4f0;border-right:1px solid var(--line);}
.side-label{font-family:'JetBrains Mono',monospace;color:var(--mut);font-size:.66rem;letter-spacing:.14em;text-transform:uppercase;margin:1.5rem 0 .6rem;}
.step{display:flex;align-items:center;gap:10px;padding:.45rem .6rem;border-radius:10px;font-size:.85rem;margin-bottom:2px;color:#333;}
.step:hover{background:#ebe8e2;} .step i{font-style:normal;font-family:'JetBrains Mono',monospace;color:var(--mut);font-size:.72rem;}
.note{border:1px solid var(--line);background:var(--card);border-radius:12px;padding:.8rem;color:var(--mut);font-size:.78rem;line-height:1.55;}
.sos{border:1px solid #f0c9bd;background:#fdf1ec;border-radius:12px;padding:.8rem;font-size:.82rem;line-height:1.55;color:#6b3a2c;}
.sos b{font-size:1.15rem;color:var(--acc);}

/* streamlit widgets */
.stTabs [data-baseweb="tab-list"]{gap:28px;background:transparent;justify-content:center;border-bottom:1px solid var(--line);margin-top:2rem;}
.stTabs [data-baseweb="tab"]{padding:.7rem .2rem;font-weight:500;color:var(--mut);height:auto;background:transparent;}
.stTabs [aria-selected="true"]{color:#111!important;} .stTabs [aria-selected="true"] *{color:#111!important;}
.stTabs [data-baseweb="tab-highlight"]{background:#111;height:2px;} .stTabs [data-baseweb="tab-border"]{display:none;}
.stButton>button,.stDownloadButton>button,.stLinkButton>a,.stFormSubmitButton>button{background:#111;border:1px solid #111;border-radius:12px;min-height:46px;font-weight:600;box-shadow:none;}
.stButton>button *,.stDownloadButton>button *,.stLinkButton>a *,.stFormSubmitButton>button *{color:#fff!important;}
.stButton>button:hover,.stDownloadButton>button:hover,.stLinkButton>a:hover,.stFormSubmitButton>button:hover{background:var(--acc);border-color:#111;}
[data-testid="stFileUploader"]{background:#fff;border:1.5px dashed #bdb8ae;border-radius:16px;padding:.5rem;}
[data-testid="stFileUploader"] section{background:transparent;}
[data-baseweb="select"]>div,.stTextInput input,.stTextArea textarea,.stNumberInput input,.stDateInput input{background:#fff!important;border-color:var(--line)!important;border-radius:12px!important;color:#111!important;}
.stProgress>div{background:#dcd8d0;border-radius:99px;} .stProgress>div>div>div{background:#111;}
[data-testid="stImage"] img{border-radius:16px;border:1px solid var(--line);}
div[data-testid="stAlert"]{background:var(--card);border:1px solid var(--line);border-radius:14px;color:#111;}
[data-testid="stExpander"]{background:var(--card);border:1px solid var(--line);border-radius:14px;margin-bottom:.6rem;}
/* ---- visibility fixes: force light widgets even in dark mode ---- */
html{color-scheme:light;}
.stMarkdown p,.stMarkdown li,.stMarkdown span{color:#4a473f;}
.stMarkdown strong,.stMarkdown b{color:#111;}
[data-testid="stWidgetLabel"],[data-testid="stWidgetLabel"] *,label,label p{color:#2b2925!important;}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] *,[data-testid="stImageCaption"]{color:#6b675f!important;}
code{background:#e8e5de!important;color:#111!important;}
[data-testid="stCode"] pre,[data-testid="stCode"] code,[data-testid="stCode"] *{background:#fff!important;color:#222!important;}
[data-testid="stSpinner"] *,[data-testid="stProgress"] p,[data-testid="stCheckbox"] p{color:#2b2925!important;}
.stTabs [data-baseweb="tab"],.stTabs [data-baseweb="tab"] *{color:#7a766d!important;}
.stTabs [data-baseweb="tab"][aria-selected="true"],.stTabs [data-baseweb="tab"][aria-selected="true"] *{color:#111!important;}
.stTabs [data-baseweb="tab-highlight"]{background:#111!important;height:2px!important;}
[data-baseweb="select"]>div,[data-baseweb="input"],[data-baseweb="textarea"],[data-testid="stNumberInputContainer"]{
  background:#fff!important;border:1px solid #dcd8d0!important;border-radius:12px!important;box-shadow:none!important;overflow:hidden;}
[data-baseweb="base-input"]{background:transparent!important;}
.stTextInput input,.stTextArea textarea,.stNumberInput input,.stDateInput input{
  background:transparent!important;border:0!important;box-shadow:none!important;color:#111!important;-webkit-text-fill-color:#111!important;}
input::placeholder,textarea::placeholder{color:#9a968d!important;-webkit-text-fill-color:#9a968d!important;opacity:1!important;}
[data-baseweb="select"] *{color:#111!important;fill:#111!important;}
[data-baseweb="select"] [data-baseweb="tag"]{background:#111!important;}
[data-baseweb="select"] [data-baseweb="tag"] *{color:#fff!important;fill:#fff!important;}
[data-testid="stNumberInputContainer"] button{background:#f1efe9!important;border:0!important;}
[data-testid="stNumberInputContainer"] button *{color:#111!important;fill:#111!important;}
[data-baseweb="popover"] [data-baseweb="menu"],[data-baseweb="popover"] ul[role="listbox"]{background:#fff!important;}
[data-baseweb="popover"] li[role="option"],[data-baseweb="popover"] li[role="option"] *{color:#111!important;}
[data-baseweb="popover"] li[role="option"]:hover,[data-baseweb="popover"] li[aria-selected="true"]{background:#efede9!important;}
[data-testid="stFileUploader"]{background:transparent!important;border:0!important;padding:0!important;}
[data-testid="stFileUploaderDropzone"]{background:#fff!important;border:1.5px dashed #bdb8ae!important;border-radius:16px!important;}
[data-testid="stFileUploaderDropzone"],[data-testid="stFileUploaderDropzone"] *{color:#5a564e!important;}
[data-testid="stFileUploaderDropzone"] button{background:#111!important;border:1px solid #111!important;}
[data-testid="stFileUploaderDropzone"] button,[data-testid="stFileUploaderDropzone"] button *{color:#fff!important;}
[data-testid="stFileUploaderFile"] *{color:#222!important;}
div[data-testid="stAlert"],[data-testid="stAlertContainer"]{background:#fff!important;border:1px solid #dcd8d0!important;border-left:4px solid #111!important;border-radius:14px!important;}
div[data-testid="stAlert"] *{color:#2b2925!important;}
.stButton>button,.stDownloadButton>button,.stFormSubmitButton>button,
[data-testid="stBaseButton-secondary"],[data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-secondaryFormSubmit"],[data-testid="stBaseButton-primaryFormSubmit"]{
  background:#111!important;border:1px solid #111!important;border-radius:12px!important;}
.stButton>button *,.stDownloadButton>button *,.stFormSubmitButton>button *,
[data-testid="stBaseButton-secondary"] *,[data-testid="stBaseButton-primary"] *,
[data-testid="stBaseButton-secondaryFormSubmit"] *,[data-testid="stBaseButton-primaryFormSubmit"] *{color:#fff!important;}
.stLinkButton a{background:#111!important;border:1px solid #111!important;border-radius:12px!important;}
.stLinkButton a,.stLinkButton a *{color:#fff!important;}
.stButton>button:hover,.stDownloadButton>button:hover,.stFormSubmitButton>button:hover,.stLinkButton a:hover{background:#ee5a2b!important;}
[data-testid="stExpander"] summary,[data-testid="stExpander"] summary *{color:#111!important;}
[data-testid="stExpander"] details{background:transparent!important;border:0!important;}
/* ---- tabs: robust selectors ---- */
[role="tablist"]{gap:28px!important;background:transparent!important;border-bottom:1px solid #dcd8d0!important;justify-content:center!important;}
button[role="tab"]{background:transparent!important;height:auto!important;padding:.7rem .4rem!important;margin-bottom:-1px;border-bottom:2px solid transparent!important;}
button[role="tab"],button[role="tab"] *{color:#6b675f!important;font-weight:500!important;}
button[role="tab"][aria-selected="true"]{border-bottom:2px solid #111!important;}
button[role="tab"][aria-selected="true"],button[role="tab"][aria-selected="true"] *{color:#111!important;}
[data-baseweb="tab-highlight"],[data-baseweb="tab-border"]{background:transparent!important;display:none!important;}
@media(max-width:900px){.stats{grid-template-columns:1fr!important;}.stat{border-right:0!important;border-bottom:1px solid var(--line)!important;}}
@media(max-width:900px){.block-container{padding:1rem 1rem 3rem;}.ggrid{grid-template-columns:1fr;}.stats{grid-template-columns:1fr 1fr;}
  .stat:nth-child(2){border-right:0;}.stat:nth-child(-n+2){border-bottom:1px solid var(--line);}.intro{grid-template-columns:1fr;}.navr span{display:none;}}
</style>
"""


def html(s: str) -> None:
    st.markdown(s, unsafe_allow_html=True)


def esc(s) -> str:
    return htmllib.escape(str(s), quote=True)


def metric_card(label: str, value, cls: str = "") -> None:
    html(f'<div class="metric"><div class="ml">{esc(label)}</div><div class="mv {cls}">{esc(value)}</div></div>')


def section(title: str, note: str = "", tag: str = "") -> None:
    chip = f'<span class="chip">{tag}</span>' if tag else ""
    html(f'<div class="sec">{chip}<h2>{title}</h2><p>{note}</p></div>')


def card_head(title: str, copy: str = "") -> None:
    html(f'<div class="ct">{title}</div><div class="cc">{copy}</div>')


# ------------------------------------------------------------ layout pieces
def render_sidebar() -> str:
    with st.sidebar:
        html(
            '<div class="brand"><span class="logo">R</span>RealTrace AI</div>'
            '<div class="cc" style="margin-top:.6rem">Generalizable forensic intelligence framework '
            "for authenticity verification of AI-generated visual content.</div>"
        )
        html('<div class="side-label">Detection Configuration</div>')
        selected = st.selectbox("Select Detection Model", list(MODEL_OPTIONS.keys()), index=4)
        st.caption(f"Checkpoint: `{MODEL_OPTIONS[selected]}`")
        html('<div class="side-label">Analysis Pipeline</div>')
        html("".join(f'<div class="step"><i>{n:02d}</i>{s}</div>' for n, s in enumerate(PIPELINE, 1)))
        html('<div class="side-label">Cyber Crime Emergency</div>')
        html(
            f'<div class="sos">Financial fraud? Call <b>{HELPLINE}</b> immediately.<br/>'
            f'Report online: <a href="{PORTAL_URL}" target="_blank">cybercrime.gov.in</a></div>'
        )
        html('<div class="side-label">System Note</div>')
        html(
            '<div class="note">Model-based analysis for research and demonstration purposes. '
            "Results should be interpreted with scientific caution.</div>"
        )
    return selected


def render_header() -> None:
    html(
        f"""
        <div class="nav">
          <div class="brand"><span class="logo">R</span>RealTrace AI</div>
        </div>
        <div class="hero">
          <div class="dm">DETECT. EXPLAIN.</div>
          <svg viewBox="0 0 1000 250" fill="none" xmlns="http://www.w3.org/2000/svg">
            <g stroke="#c9c5bc" stroke-width="1.2">
              <path d="M90 55H300L395 108"/><path d="M90 195H300L395 142"/>
              <path d="M910 55H700L605 108"/><path d="M910 195H700L605 142"/></g>
            <g fill="#111"><circle cx="90" cy="55" r="3.5"/><circle cx="90" cy="195" r="3.5"/>
              <circle cx="910" cy="55" r="3.5"/><circle cx="910" cy="195" r="3.5"/></g>
            <g fill="#f8f7f4" stroke="#cfcbc2"><rect x="150" y="44" width="84" height="22" rx="11"/>
              <rect x="150" y="184" width="84" height="22" rx="11"/><rect x="766" y="44" width="84" height="22" rx="11"/>
              <rect x="766" y="184" width="84" height="22" rx="11"/></g>
            <g font-size="10" fill="#444" text-anchor="middle" font-family="JetBrains Mono, monospace">
              <text x="192" y="59">Upload</text><text x="192" y="199">Grad-CAM</text>
              <text x="808" y="59">FFT · DCT</text><text x="808" y="199">PDF report</text></g>
            <rect x="395" y="75" width="210" height="100" rx="28" fill="#e3e0da"/>
            <rect x="410" y="88" width="180" height="74" rx="20" fill="#f6f4f0"/>
            <text x="500" y="141" text-anchor="middle" font-size="50" font-weight="900" fill="#111" font-family="Doto, monospace">R</text>
          </svg>
          <div class="dm">PREVENT.</div>
          <p class="sub">RealTrace AI brings explainable deep-learning forensics, cyber-safety awareness and a guided
            complaint workflow together in one place.</p>
          <div class="ctas">
            <a class="btn acc" href="{PORTAL_URL}" target="_blank" rel="noopener">Report a Cyber Crime</a>
            <a class="btn light" href="tel:{HELPLINE}">Call {HELPLINE}</a>
          </div>
        </div>
        """
    )


def render_stats() -> None:
    stats = [
        (str(len(PIPELINE)).zfill(2), "Analysis stages", "From classification to forensic report"),
        ("03", "Image formats", "JPG, PNG and WEBP evidence"),
        (HELPLINE, "Cyber crime helpline", "Report financial fraud immediately"),
    ]
    cells = "".join(
        f'<div class="stat"><div class="k">{esc(k)}</div><div class="dm">{esc(v)}</div><small>{esc(s)}</small></div>'
        for v, k, s in stats
    )
    html(f'<div class="stats">{cells}</div>')


def render_intro() -> None:
    html(
        """
        <div class="intro">
          <div>
            <h2>Introducing RealTrace. <span>Forensic models capable of</span> explaining how an image was made.</h2>
            <p>Beyond a real-or-fake label: heat-maps show what influenced the decision and frequency
               spectra expose artefacts that generators leave behind.</p>
            <a class="btn dark" href="https://en.wikipedia.org/wiki/Deepfake" target="_blank" rel="noopener">Read More</a>
          </div>
          <div class="dots"></div>
        </div>
        """
    )


# ------------------------------------------------------------ detection tab
def render_result_card(result: dict, selected_model: str, cls: str) -> None:
    section("Classification Result", "Model output", "Result")
    c1, c2, c3 = st.columns(3)
    with c1:
        label = "Classified as authentic capture" if cls == "real" else "Classified as AI-generated"
        html(
            f'<div class="metric"><div class="ml">Prediction</div>'
            f'<div class="mv {cls}">{esc(result["prediction"])}</div>'
            f'<div class="pill {cls}">{label}</div></div>'
        )
    with c2:
        metric_card("Model confidence", f'{result["confidence"] * 100:.2f}%')
    with c3:
        metric_card("Selected model", selected_model)


def render_probability_section(result: dict) -> None:
    section("Prediction Probabilities", "Softmax output", "Probabilities")
    p1, p2 = st.columns(2)
    with p1:
        with st.container(border=True):
            card_head("Real Probability", "Likelihood assigned to the authentic-capture class.")
            st.progress(float(result["real_probability"]), text=f'{result["real_probability"] * 100:.2f}%')
    with p2:
        with st.container(border=True):
            card_head("AI-Generated Probability", "Likelihood assigned to the AI-generated class.")
            st.progress(float(result["ai_probability"]), text=f'{result["ai_probability"] * 100:.2f}%')
    st.info(
        "Model confidence represents the model's certainty in its classification. "
        "It is not the probability that the image is genuinely authentic. "
        "Images from unseen generators may be misclassified with high confidence."
    )


def render_gradcam_section(result: dict) -> None:
    section("Explainable AI — Grad-CAM", "Class-activation overlay", "Explainability")
    with st.container(border=True):
        st.image(
            result["gradcam_overlay"],
            caption="Regions contributing strongly to the model prediction",
            use_container_width=True,
        )
    st.info(
        "Grad-CAM indicates image regions that contributed strongly to the model's prediction. "
        "A highlighted region is not definitive proof that the region itself is fake."
    )


def spectrum_plot(data) -> None:
    fig = plt.figure(figsize=(6, 5))
    plt.imshow(data, cmap="magma")
    plt.axis("off")
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    st.image(buf, use_container_width=True)


def render_frequency_section(result: dict) -> None:
    section("Frequency-Domain Forensics", "Spectral representations", "Spectral")
    f1, f2 = st.columns(2)
    with f1:
        with st.container(border=True):
            card_head("FFT Magnitude Spectrum", "Frequency representation generated using the Fast Fourier Transform.")
            spectrum_plot(result["fft"])
    with f2:
        with st.container(border=True):
            card_head("DCT Magnitude Spectrum", "Spatial-frequency representation generated using the Discrete Cosine Transform.")
            spectrum_plot(result["dct"])


def render_summary_section(result: dict, selected_model: str, cls: str) -> None:
    section("Analysis Summary", "Values returned by the inference pipeline", "Summary")
    s1, s2, s3 = st.columns(3)
    with s1:
        metric_card("Selected model", selected_model)
        metric_card("Internal model name", result["model_name"])
    with s2:
        metric_card("Predicted class", result["prediction"], cls)
        metric_card("Model confidence", f'{result["confidence"] * 100:.2f}%')
    with s3:
        metric_card("Real probability", f'{result["real_probability"] * 100:.2f}%')
        metric_card("AI-generated probability", f'{result["ai_probability"] * 100:.2f}%')


def render_report_section(image: Image.Image, result: dict) -> None:
    section("Forensic Analysis Report", "PDF export", "Report")
    with st.container(border=True):
        card_head(
            "Downloadable report",
            "Download a PDF containing the classification result, explainability visualization, "
            "and frequency-domain analysis. It can be attached as supporting information when you report a crime.",
        )
        report = generate_report(image, result)
        st.download_button(
            "Download Forensic Analysis Report",
            data=report.getvalue(),
            file_name="RealTrace_AI_Forensic_Report.pdf",
            mime="application/pdf",
        )


def render_disclaimer() -> None:
    html(
        """
        <div class="disclaimer"><b>Scientific disclaimer</b><br/>
        RealTrace AI provides model-based forensic analysis. The classification, confidence score,
        Grad-CAM visualization and frequency-domain representations should not be treated as
        definitive forensic proof. Results may be less reliable for AI generators or image
        distributions not represented during model training.</div>
        """
    )


def detection_tab(selected_model: str, checkpoint_path: str) -> None:
    section("Image Evidence", "JPG · JPEG · PNG · WEBP", "Upload")
    with st.container(border=True):
        card_head(
            "Upload an image for examination",
            "Evidence is analyzed only after you initiate the forensic workflow.",
        )
        uploaded_file = st.file_uploader(
            "Upload image evidence",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed",
        )

    if uploaded_file is None:
        return
    try:
        image = Image.open(uploaded_file).convert("RGB")
        left, right = st.columns([1.45, 1], gap="large")
        with left:
            with st.container(border=True):
                st.image(image, caption="Evidence preview", use_container_width=True)
        with right:
            card_head("Evidence metadata")
            metric_card("File name", uploaded_file.name)
            metric_card("Dimensions", f"{image.width} × {image.height} px")
            metric_card("Format", uploaded_file.type or "RGB image")
            analyze = st.button("Analyze Image", type="primary", use_container_width=True)

        if analyze:
            with st.spinner("Running forensic analysis..."):
                result = analyze_image(image, checkpoint_path)
            st.success("Analysis completed successfully.")
            cls = "real" if str(result["prediction"]).upper() == "REAL" else "generated"
            render_result_card(result, selected_model, cls)
            render_probability_section(result)
            render_gradcam_section(result)
            render_frequency_section(result)
            render_summary_section(result, selected_model, cls)
            render_report_section(image, result)
            if cls == "generated":
                st.warning("If this image is being used to harm, harass or defraud you, open the **Report Crime** tab.")
            render_disclaimer()
    except Exception as error:
        st.error(f"Analysis failed: {error}")


# ------------------------------------------------------------ awareness tab
def awareness_tab() -> None:
    section("Latest News & Alerts", "Live headlines on AI-driven cyber crime (refreshed every 30 minutes)", "Awareness")
    topic = st.selectbox("Choose a topic", list(NEWS_TOPICS.keys()), key="news_topic")
    with st.spinner("Fetching latest headlines..."):
        items, err = fetch_news(NEWS_TOPICS[topic])
    if items:
        for it in items:
            html(
                f'<a class="news" href="{esc(it["link"])}" target="_blank" rel="noopener">'
                f'<div class="nt">{esc(it["title"])}</div>'
                f'<div class="nm">📰 {esc(it["source"])} · {esc(it["date"])}</div></a>'
            )
        st.caption("Headlines are fetched from Google News RSS and open on the publisher's website.")
    else:
        st.info(
            "Live headlines could not be loaded (the server may be offline or blocking outbound requests). "
            "Search the same topic directly:"
        )
        q = urllib.parse.quote(NEWS_TOPICS[topic])
        st.link_button("Search on Google News", f"https://news.google.com/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en")
        if err:
            st.caption(f"Technical detail: {err}")

    section("Know the Threats", "Common AI-enabled crimes", "Threats")
    gcards([
        (t, d, "https://news.google.com/search?q=" + urllib.parse.quote(t + " India") + "&hl=en-IN&gl=IN&ceid=IN:en")
        for _, t, d in THREATS
    ])

    section("How to Protect Yourself", "Practical prevention tips", "Prevention")
    for i, (head, tips) in enumerate(PREVENTION.items()):
        with st.expander(head, expanded=(i == 0)):
            for t in tips:
                st.markdown(f"- {t}")

    section("Quick Self-Check", "Tick what you already do", "Checklist")
    with st.container(border=True):
        checks = [
            "My social media accounts are private",
            "Two-factor authentication is enabled on important accounts",
            "My family has a code word for emergency money requests",
            "I know that 'digital arrest' does not exist in law",
            "I know the cyber crime helpline 1930 and the portal cybercrime.gov.in",
            "I verify viral videos with trusted sources before sharing",
        ]
        done = sum(st.checkbox(c, key=f"chk{i}") for i, c in enumerate(checks))
        st.progress(done / len(checks), text=f"Cyber-safety score: {done}/{len(checks)}")
        if done == len(checks):
            st.success("Excellent! You follow all the key safety practices.")
        elif done >= 4:
            st.info("Good. Work on the remaining items to be even safer.")
        else:
            st.warning("Your exposure is high. Start with the unticked items above.")


# ------------------------------------------------------------ reporting tab
def build_complaint_text(d: dict) -> str:
    lines = [
        "CYBER CRIME COMPLAINT DRAFT (prepared with RealTrace AI)",
        f"Prepared on: {date.today().strftime('%d %B %Y')}",
        "Use this draft to fill the form on https://cybercrime.gov.in",
        "=" * 60,
        f"Type of crime     : {d['crime']}",
        f"Date of incident  : {d['when']}",
        f"State / UT        : {d['state']}",
        f"Platform / medium : {d['platform'] or 'N/A'}",
        f"Financial loss    : Rs. {d['loss']:.2f}" if d["loss"] else "Financial loss    : None",
        "",
        "COMPLAINANT",
        f"Name   : {d['name'] or 'Withheld'}",
        f"Mobile : {d['mobile'] or 'Withheld'}",
        f"Email  : {d['email'] or 'Withheld'}",
        "",
        "SUSPECT DETAILS (URLs, handles, numbers, UPI/bank IDs)",
        d["suspect"] or "Unknown",
        "",
        "DESCRIPTION OF INCIDENT",
        d["desc"],
        "",
        "EVIDENCE AVAILABLE",
        *(f"- {e}" for e in d["evidence"]),
        "",
        "Declaration: The information provided above is true to the best of my knowledge.",
    ]
    return "\n".join(lines)


def reporting_tab() -> None:
    section("Report a Cyber Crime", "Official reporting guidance for India", "Report")
    c1, c2 = st.columns([1.3, 1], gap="large")
    with c1:
        with st.container(border=True):
            card_head(
                "National Cyber Crime Reporting Portal",
                "Run by the Indian Cyber Crime Coordination Centre (I4C), Ministry of Home Affairs. "
                "Complaints are forwarded to the concerned State/UT police.",
            )
            b1, b2, b3 = st.columns(3)
            with b1:
                st.link_button("Open Portal", PORTAL_URL, use_container_width=True)
            with b2:
                st.link_button("File Complaint", "https://cybercrime.gov.in/Webform/Accept.aspx", use_container_width=True)
            with b3:
                st.link_button("Track Complaint", "https://cybercrime.gov.in/Webform/CrimeStatus.aspx", use_container_width=True)
            st.warning(
                f"**Lost money?** Call **{HELPLINE}** first, as quick reporting increases the chance of freezing the funds, "
                "then file on the portal."
            )
    with c2:
        html('<div class="ct" style="margin-bottom:.6rem">Contacts & helplines</div>')
        for name, val, desc in CONTACTS:
            v = f'<a href="{esc(val)}" target="_blank">{esc(val)}</a>' if val.startswith("http") else esc(val)
            html(f'<div class="contact"><b>{esc(name)}</b><br/><span class="v">{v}</span><div class="d">{esc(desc)}</div></div>')

    section("Step-by-Step Procedure", "How to file on cybercrime.gov.in", "Procedure")
    pc1, pc2 = st.columns(2)
    for i, (t, d) in enumerate(PROCEDURE, 1):
        with (pc1 if i <= 4 else pc2):
            html(f'<div class="proc"><div class="n">{i}</div><div><b>{esc(t)}</b><span>{esc(d)}</span></div></div>')

    section("Complaint Draft Generator", "Prepare your details before filing, then download", "Format")
    with st.container(border=True):
        card_head("Fill in the details", "Nothing is stored. The draft is generated in your browser session only.")
        with st.form("complaint_form"):
            a, b = st.columns(2)
            with a:
                crime = st.selectbox("Type of crime *", CRIME_TYPES)
                when = st.date_input("Date of incident *", value=date.today(), max_value=date.today())
                state = st.selectbox("State / UT where it occurred *", INDIAN_STATES, index=INDIAN_STATES.index("Rajasthan"))
                platform = st.text_input("Platform / medium", placeholder="Instagram, WhatsApp, phone call, website...")
                loss = st.number_input("Financial loss (Rs.)", min_value=0.0, step=100.0)
            with b:
                name = st.text_input("Your name (optional)")
                mobile = st.text_input("Mobile number (optional)")
                email = st.text_input("Email (optional)")
                suspect = st.text_area("Suspect details", placeholder="Profile URL, phone number, UPI ID, bank account, email...", height=108)
            desc = st.text_area(
                "Describe what happened *",
                placeholder="Explain in chronological order: what happened, when, how you were contacted, what was demanded...",
                height=150,
            )
            evidence = st.multiselect("Evidence you have", EVIDENCE)
            submitted = st.form_submit_button("Generate Complaint Draft", use_container_width=True)

        if submitted:
            if len(desc.strip()) < 30:
                st.error("Please describe the incident in at least 30 characters.")
            elif mobile.strip() and not (mobile.strip().replace("+91", "").replace(" ", "").isdigit()
                                         and len(mobile.strip().replace("+91", "").replace(" ", "")) == 10):
                st.error("Enter a valid 10-digit mobile number or leave it blank.")
            else:
                text = build_complaint_text(
                    dict(crime=crime, when=when.strftime("%d-%m-%Y"), state=state, platform=platform, loss=loss,
                         name=name, mobile=mobile, email=email, suspect=suspect, desc=desc.strip(), evidence=evidence)
                )
                st.success("Draft ready. Copy the details onto the portal form and attach your evidence.")
                st.code(text, language="text")
                st.download_button("Download Draft (.txt)", data=text, file_name="Cyber_Complaint_Draft.txt", mime="text/plain")

    section("Evidence Checklist & Legal Context", "Preserve proof and know the applicable provisions", "Guidance")
    e1, e2 = st.columns(2, gap="large")
    with e1:
        with st.container(border=True):
            card_head("Preserve before you report", "Do not delete anything, even if it is distressing.")
            got = sum(st.checkbox(e, key=f"ev{i}") for i, e in enumerate(EVIDENCE))
            st.progress(got / len(EVIDENCE), text=f"{got}/{len(EVIDENCE)} collected")
    with e2:
        with st.container(border=True):
            card_head("Relevant laws (indicative)", "The police decide the final sections. This is not legal advice.")
            for t, d in LAWS:
                st.markdown(f"**{t}**  \n{d}")
    st.info(
        "Women and children can report anonymously on the portal. "
        "You may also visit the nearest police station or State cyber cell in person, and ask for an FIR."
    )


def gcards(items) -> None:
    """Pastel glass cards: (title, description, link) -> numbered grid with arrow button."""
    cards = "".join(
        f'<div class="gcard g{i}"><div class="gn">{i:02d}</div><h4>{esc(t)}</h4><p>{esc(d)}</p>'
        f'<a class="go" href="{esc(u)}" target="_blank" rel="noopener" title="Open">→</a></div>'
        for i, (t, d, u) in enumerate(items, 1)
    )
    html(f'<div class="ggrid">{cards}</div>')


def render_feature_grid() -> None:
    section("What RealTrace offers", "Detect, understand, protect and report", "Platform")
    gcards([
        ("Cyber-safety awareness", "Live headlines, threat guides and prevention tips to stay protected.",
         "https://news.google.com/search?q=deepfake%20India&hl=en-IN&gl=IN&ceid=IN:en"),
        ("Fraud call & SMS check", "Report suspected fraud calls and messages through the DoT Sanchar Saathi portal.",
         "https://sancharsaathi.gov.in"),
        ("Official crime reporting", "Guided workflow for filing on the National Cyber Crime Reporting Portal.",
         PORTAL_URL),
    ])


def render_footer() -> None:
    html(
        '<div class="footer">RealTrace AI · University final-year project demonstration · '
        "Always verify details on official government websites before acting.</div>"
    )


# ---------------------------------------------------------------- main
html(CSS)
selected_model = render_sidebar()

try:
    checkpoint_path = get_checkpoint(MODEL_OPTIONS[selected_model])
except Exception as error:
    st.error(f"Failed to download model checkpoint: {error}")
    st.stop()

render_header()
render_stats()
render_intro()
render_feature_grid()
tab_detect, tab_aware, tab_report = st.tabs(["🔍 Detection", "📢 Awareness", "🚨 Report Crime"])
with tab_detect:
    detection_tab(selected_model, checkpoint_path)
with tab_aware:
    awareness_tab()
with tab_report:
    reporting_tab()
render_footer()








