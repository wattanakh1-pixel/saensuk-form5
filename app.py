import re
import streamlit as st
from google import genai
from google.genai import types
from pydantic import BaseModel

st.set_page_config(page_title="ระบบตรวจแบบฟอร์มที่ 5 | โรงเรียนแสนสุข",
                   page_icon="📝", layout="wide")

MODEL = "gemini-3.5-flash-lite"
MAX_TOTAL_MB = 18
FILE_TYPES = ["pdf", "png", "jpg", "jpeg"]
FORMS = [f"แบบฟอร์มที่ {i}" for i in range(1, 6)]
INDICATORS = [
    "ปัญหาผู้เรียนและหลักฐานรองรับ (ฟอร์ม 1)",
    "ความต่อเนื่องของวงจร PLC (แบบฟอร์ม 2–4 สู่ 5)",
    "ชื่อหัวข้อวิจัย/IS",
    "ตัวแปรต้นและตัวแปรตาม",
    "เครื่องมือวัดผลและวิธีเก็บข้อมูล",
    "การมุ่งพัฒนา \"ทักษะ\" ตามกลุ่มสาระฯ",
    "ความสอดคล้องกับทฤษฎีพหุปัญญา 9 ด้าน / A2D",
    "กระบวนการเรียนรู้เชิงรุกและบทบาทครู",
    "ผลลัพธ์ผู้เรียนและหลักฐานเชิงประจักษ์ (ฟอร์ม 4)",
    "ศักยภาพการขยายผลสู่ Best Practice",
]
GK_NOTE = "ขาดหลักฐานแบบฟอร์มที่ 1–4 ครบถ้วน ยังไม่เข้าเกณฑ์คัดเลือก Best Practice"


# ---------- โครงสร้างคำตอบที่บังคับให้ AI ตอบ ----------
class IndicatorResult(BaseModel):
    no: int
    evidence_found: str
    missing: str
    score: int
    suggestion: str


class Evaluation(BaseModel):
    teacher_name: str
    subject_group: str
    research_title: str
    target_group: str
    gatekeeper_note: str
    data_conflicts: list[str]
    indicators: list[IndicatorResult]
    strengths: list[str]
    urgent_improvements: list[str]
    best_practice_path: list[str]


@st.cache_data
def load_spec() -> str:
    with open("evaluation_spec.txt", encoding="utf-8") as f:
        return f.read()


def system_prompt(spec: str) -> str:
    items = "\n".join(f"{i}. {t}" for i, t in enumerate(INDICATORS, 1))
    return f"""คุณคือ "กรรมการผู้พิจารณาผลงานวิจัยในชั้นเรียนและ Best Practice (1 ใน 3 ท่าน)" ของโรงเรียนแสนสุข
ตรวจประเมินแบบฟอร์มที่ 5 โดยเชื่อมโยงความต่อเนื่องจากแบบฟอร์มที่ 1–4 อย่างเที่ยงธรรม เคร่งครัดตามหลักวิชาการ
ตรงไปตรงมา แต่ใช้ภาษาสร้างสรรค์แบบกัลยาณมิตร

=== เกณฑ์การประเมินของโรงเรียน (ยึดถือ 100%) ===
{spec}

=== ตัวชี้วัด 10 ข้อ (ให้คะแนนข้อละ 1–5 ครบทุกข้อ ใช้ no = 1–10) ===
{items}

=== กติกาเคร่งครัด ===
1. ประเมินจากหลักฐานที่ปรากฏในไฟล์เท่านั้น ห้ามคิดแทนหรือเติมข้อมูลที่ผู้ส่งไม่ได้เขียน
2. ห้ามให้ 4–5 คะแนน หากไม่มีหลักฐานเชิงประจักษ์ อ้างทฤษฎีผิวเผิน หรือไม่มีตัวเลขเทียบก่อน–หลังที่ชัดเจน
3. ข้อ 6: หากชื่อเรื่องเน้นทักษะ แต่เครื่องมือวัดแค่ความรู้ความจำ ไม่มีชิ้นงานหรือการวัดทักษะจริง ให้ไม่เกิน 2
4. ข้อ 7: หากไม่กล่าวถึงพหุปัญญาเลยและไม่มี A2D ให้ 1
   หากกล่าวถึงพหุปัญญากว้าง ๆ ไม่ระบุด้านจาก 9 ด้าน และไม่เชื่อมโยงทักษะการรู้คิด ให้ไม่เกิน 2
5. ข้อ 9: หากไม่มีการเปรียบเทียบก่อน–หลัง หรือไม่มีหลักฐานจากแบบฟอร์มที่ 4 ให้ไม่เกิน 2
   หากมีตัวเลขแต่ไม่ตรงกันระหว่างเอกสาร ไม่ระบุคะแนนเต็ม/จำนวนนักเรียน หรือเปรียบเทียบคนละกลุ่ม
   ให้ไม่เกิน 3 และบันทึกทุกจุดที่ขัดแย้งลงใน data_conflicts
6. หากแบบฟอร์มใดขาด ให้คะแนนตัวชี้วัดที่เกี่ยวข้องตามจริง (ระดับ 1–2)
7. evidence_found = สิ่งที่พบจริง (อ้างข้อความ/ตัวเลขจากเอกสาร), missing = สิ่งที่ขาด,
   suggestion = ข้อเสนอแนะที่ทำได้จริงและเป็นรูปธรรม
8. urgent_improvements ระบุเฉพาะจุดที่ได้ต่ำกว่า 4 โดยเฉพาะเรื่องทักษะ พหุปัญญา
   และความเชื่อมโยงตัวแปร–เครื่องมือ
9. best_practice_path แนะนำรูปธรรม เช่น การตั้งชื่อโมเดล การผูกกับ A2D การวัดก่อน–หลังในกลุ่มเดิม
10. ไม่ต้องรวมคะแนนหรือตัดสินผล ระบบจะคำนวณเอง
11. ห้ามใช้คำว่า "มติคณะกรรมการคัดเลือก" โดยเด็ดขาด
12. ตอบเป็นภาษาไทยทั้งหมด"""


def mime_of(name: str) -> str:
    n = name.lower()
    if n.endswith(".pdf"):
        return "application/pdf"
    if n.endswith(".png"):
        return "image/png"
    return "image/jpeg"


def run_ai(api_key, uploads, extras, missing) -> Evaluation:
    client = genai.Client(api_key=api_key)
    contents = []
    for label, f in uploads.items():
        if f:
            contents.append(f"===== {label} (ไฟล์: {f.name}) =====")
            contents.append(types.Part.from_bytes(data=f.getvalue(), mime_type=mime_of(f.name)))
    for f in extras:
        contents.append(f"===== หลักฐานเพิ่มเติม (ไฟล์: {f.name}) =====")
        contents.append(types.Part.from_bytes(data=f.getvalue(), mime_type=mime_of(f.name)))
    gate = "ครบทุกแบบฟอร์ม" if not missing else "ไม่ได้อัปโหลด: " + ", ".join(missing)
    contents.append(f"ผลตรวจไฟล์โดยระบบ (Gatekeeper): {gate}\nโปรดประเมินตามกติกา")

    resp = client.models.generate_content(
        model=MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt(load_spec()),
            response_mime_type="application/json",
            response_schema=Evaluation,
            temperature=0,
        ),
    )
    return resp.parsed or Evaluation.model_validate_json(resp.text)


# ---------- คำนวณคะแนนและตัดสินผลด้วยโค้ด (ไม่ให้ AI คิดเลข) ----------
def compute(ev: Evaluation, gate_ok: bool) -> dict:
    by_no = {r.no: r for r in ev.indicators}
    scores = {n: max(1, min(5, by_no[n].score)) if n in by_no else 1 for n in range(1, 11)}
    raw = sum(scores.values())
    net = raw * 2
    min_s = min(scores.values())
    min_items = [n for n, s in scores.items() if s == min_s]
    below3 = [n for n, s in scores.items() if s < 3]

    reasons = []
    if not gate_ok:
        reasons.append(GK_NOTE)
    if net < 80:
        reasons.append(f"คะแนนสุทธิ {net} ยังไม่ถึง 80")
    if below3:
        reasons.append(f"มีตัวชี้วัดต่ำกว่า 3 (ข้อ {', '.join(map(str, below3))})")

    if gate_ok and net >= 80 and min_s >= 3:
        code, text = "PASS_BEST_PRACTICE", "ผ่านเกณฑ์ Best Practice — เสนอเข้าสู่การพิจารณาคัดเลือก Best Practice"
    elif net >= 80:
        code, text = ("PASS_RESEARCH_DOWNGRADED",
                      "ผ่านการจัดทำวิจัยในชั้นเรียน — คะแนนถึง 80 แต่ติดเงื่อนไข จึงยังไม่เข้าเกณฑ์ Best Practice")
    elif net >= 60:
        code, text = "PASS_RESEARCH", "ผ่านการจัดทำวิจัยในชั้นเรียน — ให้จัดทำรูปเล่มวิจัยในชั้นเรียน"
    else:
        code, text = "REVISE_FORM_5", "ปรับปรุงแบบฟอร์มที่ 5 — ปรับตามข้อเสนอแนะแล้วส่งประเมินใหม่"

    return dict(scores=scores, raw=raw, net=net, min_s=min_s, min_items=min_items,
                code=code, text=text, reasons=reasons, need_raw=max(0, 40 - raw), below3=below3)


def cell(s) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ").strip() or "-"


def build_report(ev: Evaluation, r: dict, gate_ok: bool, missing: list) -> str:
    by_no = {x.no: x for x in ev.indicators}
    gate = "ครบถ้วน (ผ่าน)" if gate_ok else f"ไม่ครบ — ขาด {', '.join(missing)} ({GK_NOTE})"
    L = [
        "### ใบประเมินและเช็กลิสต์การตรวจแบบฟอร์มที่ 5 (รายบุคคล)",
        f"- **ชื่อ–สกุลผู้เสนอผลงาน:** {ev.teacher_name} | **กลุ่มสาระการเรียนรู้:** {ev.subject_group}",
        f"- **ชื่อเรื่องวิจัย/IS ที่เสนอ:** {ev.research_title}",
        f"- **ระดับชั้น/กลุ่มเป้าหมาย:** {ev.target_group}",
        f"- **การตรวจสอบร่องรอยแบบฟอร์ม 1–4 (Gatekeeper):** {gate} — {ev.gatekeeper_note}",
    ]
    if ev.data_conflicts:
        L += ["", "**ข้อมูลที่ขัดแย้งกัน (ควรชี้แจง):**"] + [f"- {c}" for c in ev.data_conflicts]

    L += ["", "#### ตารางเช็กลิสต์และคะแนนประเมินรายตัวชี้วัด",
          "| ข้อ | ประเด็นตรวจ | หลักฐานที่พบ/จุดที่ขาด | ผลตรวจ | คะแนน (1–5) | ข้อเสนอแนะเชิงสร้างสรรค์ |",
          "| :---: | :--- | :--- | :---: | :---: | :--- |"]
    for n in range(1, 11):
        x = by_no.get(n)
        s = r["scores"][n]
        found = f"**พบ:** {cell(x.evidence_found)} **ขาด:** {cell(x.missing)}" if x else "ไม่ได้รับการประเมิน"
        sug = cell(x.suggestion) if x else "-"
        L.append(f"| {n} | {INDICATORS[n-1]} | {found} | {'ผ่าน' if s >= 3 else 'ปรับปรุง'} | {s} | {sug} |")

    plus = " + ".join(str(r["scores"][n]) for n in range(1, 11))
    L += ["", "#### สรุปผลการประเมิน (รายบุคคล)",
          f"- **คะแนนดิบรวม:** {plus} = **{r['raw']} / 50 คะแนน**",
          f"- **คะแนนสุทธิ (× 2):** {r['raw']} × 2 = **{r['net']} / 100 คะแนน (ร้อยละ {r['net']})**",
          f"- **คะแนนต่ำสุดใน 10 ตัวชี้วัด:** **{r['min_s']} คะแนน** (ข้อที่ {', '.join(map(str, r['min_items']))})",
          f"- **ความเห็นของกรรมการผู้พิจารณา:** **{r['text']} ({r['code']})**"]
    if r["code"] != "PASS_BEST_PRACTICE":
        L.append(f"  - *ยังไม่เข้าเกณฑ์ Best Practice:* {' และ '.join(r['reasons'])}")

    L += ["", "#### ข้อเสนอแนะภาพรวมเพื่อการพัฒนาต่อยอด", "1. **จุดแข็งของผลงาน:**"]
    L += [f"   - {s}" for s in ev.strengths] or ["   - -"]
    L += ["2. **ประเด็นที่ควรปรับปรุงเร่งด่วน:**"]
    L += [f"   - {s}" for s in ev.urgent_improvements] or ["   - ไม่มี"]
    L += ["3. **แนวทางยกระดับสู่ Best Practice:**"]
    L += [f"   - {s}" for s in ev.best_practice_path] or ["   - -"]

    if r["code"] != "PASS_BEST_PRACTICE":
        parts = []
        if r["need_raw"] > 0:
            parts.append(f"เพิ่มคะแนนดิบอีกอย่างน้อย **{r['need_raw']} คะแนน** (ให้ถึง 40/50 = 80 คะแนนสุทธิ)")
        if r["below3"]:
            parts.append(f"ยกข้อ {', '.join(map(str, r['below3']))} ให้ได้อย่างน้อย 3 คะแนน")
        if not gate_ok:
            parts.append("ส่งแบบฟอร์มให้ครบ 1–5")
        L += ["", f"**เส้นทางสู่ Best Practice:** {' และ '.join(parts)}"]
    return "\n".join(L)


# ---------- หน้าจอ ----------
st.title("📝 ระบบตรวจแบบฟอร์มที่ 5 ด้วยตนเอง")
st.caption("โรงเรียนแสนสุข ปีการศึกษา 2569 · วิจัยในชั้นเรียนและ Best Practice")

access = st.secrets.get("ACCESS_CODE", "")
if access and st.text_input("รหัสเข้าใช้งาน (ขอได้จากฝ่ายวิชาการ)", type="password") != access:
    st.info("กรุณากรอกรหัสเข้าใช้งาน")
    st.stop()

st.warning("ผลนี้เป็นการประเมินเบื้องต้นด้วย AI เพื่อให้ครูตรวจผลงานของตนเองก่อนส่งจริง "
           "ไม่ใช่ผลการตัดสินอย่างเป็นทางการของคณะกรรมการ")

st.subheader("1) อัปโหลดแบบฟอร์ม (PDF หรือรูปภาพ)")
cols = st.columns(5)
uploads = {lbl: cols[i].file_uploader(lbl, type=FILE_TYPES, key=lbl) for i, lbl in enumerate(FORMS)}
extras = st.file_uploader("หลักฐานเพิ่มเติม เช่น แบบฟอร์มสะท้อนผล ตารางคะแนน Rubric (ไม่บังคับ)",
                          type=FILE_TYPES, accept_multiple_files=True) or []

missing = [lbl for lbl, f in uploads.items() if f is None]
gate_ok = not missing
if missing:
    st.error("Gatekeeper: ยังขาด " + ", ".join(missing) + " — ระบบตรวจได้ แต่จะไม่เข้าเกณฑ์ Best Practice")
else:
    st.success("Gatekeeper: อัปโหลดแบบฟอร์มที่ 1–5 ครบแล้ว")

total_mb = sum(len(f.getvalue()) for f in [*uploads.values(), *extras] if f) / 1_048_576
st.caption(f"ขนาดไฟล์รวม {total_mb:.1f} MB (ไม่เกิน {MAX_TOTAL_MB} MB)")

st.subheader("2) ตรวจประเมิน")
if st.button("🔍 ตรวจประเมิน", type="primary", disabled=len(missing) == 5):
    if total_mb > MAX_TOTAL_MB:
        st.error("ไฟล์ใหญ่เกินไป กรุณาบีบอัด PDF หรือลดความละเอียดรูปภาพ")
        st.stop()
    with st.spinner("กรรมการ AI กำลังอ่านเอกสาร อาจใช้เวลา 1–2 นาที..."):
        try:
            ev = run_ai(st.secrets["GEMINI_API_KEY"], uploads, extras, missing)
        except Exception as e:
            st.error(f"ตรวจไม่สำเร็จ กรุณาลองใหม่อีกครั้ง ({e})")
            st.stop()
    r = compute(ev, gate_ok)

    c1, c2, c3 = st.columns(3)
    c1.metric("คะแนนดิบ", f"{r['raw']} / 50")
    c2.metric("คะแนนสุทธิ", f"{r['net']} / 100")
    c3.metric("คะแนนต่ำสุด", f"{r['min_s']} (ข้อ {', '.join(map(str, r['min_items']))})")
    show = {"PASS_BEST_PRACTICE": st.success, "PASS_RESEARCH_DOWNGRADED": st.warning,
            "PASS_RESEARCH": st.info, "REVISE_FORM_5": st.error}[r["code"]]
    show(f"ความเห็นของกรรมการผู้พิจารณา: {r['text']}")

    report = build_report(ev, r, gate_ok, missing)
    st.markdown(report)
    safe_name = re.sub(r'[\\/:*?"<>|]', "_", ev.teacher_name or "ครู")
    st.download_button("⬇️ ดาวน์โหลดใบประเมิน (.md)", report.encode("utf-8"),
                       file_name=f"ใบประเมิน_{safe_name}.md", mime="text/markdown")

# ---------- เครดิตผู้พัฒนา ----------
st.markdown("---")
st.markdown("<p style='text-align: center; color: gray; font-size: 14px;'>พัฒนาโดย <b>ทีมงานวิจัย โรงเรียนแสนสุข</b> ปีการศึกษา 2569</p>", unsafe_allow_html=True)
