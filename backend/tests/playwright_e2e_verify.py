"""Headless Playwright E2E verifier exercising all 10 StudyMate pages & Phase 10A features against the live stack."""

from __future__ import annotations

import os
from pathlib import Path
import time
from playwright.sync_api import sync_playwright

BASE_URL = "http://127.0.0.1:5173"


def run_e2e(screenshot_dir: Path | None = None) -> None:
    sample_file = Path(r"D:\StudyMateCache\temp\pw_os_notes.txt")
    sample_file.parent.mkdir(parents=True, exist_ok=True)
    sample_file.write_text(
        "Operating Systems Deadlock Lecture Notes\n\n"
        "Coffman Conditions: Mutual Exclusion, Hold and Wait, No Preemption, and Circular Wait must hold for deadlock.\n"
        "Banker's Algorithm is a deadlock avoidance scheme that checks resource allocation safety.\n"
        "Page Fault is an interrupt raised when an unmapped virtual page is accessed.\n"
        "Thrashing is excessive paging activity when working sets exceed physical frames.\n",
        encoding="utf-8",
    )

    chrome_exe = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    edge_exe = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    exec_path = chrome_exe if os.path.exists(chrome_exe) else edge_exe

    console_errors: list[str] = []
    page_errors: list[str] = []
    server_500s: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=exec_path, headless=True)
        context = browser.new_context(viewport={"width": 1366, "height": 900})
        page = context.new_page()

        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.on("pageerror", lambda err: page_errors.append(str(err)))
        page.on(
            "response",
            lambda res: server_500s.append(f"{res.status} {res.url}") if res.status >= 500 else None,
        )

        ts = int(time.time())
        email = f"pw_{ts}@example.com"

        # 1. Auth -> Register + Student-focused Dashboard
        page.goto(f"{BASE_URL}/auth", wait_until="networkidle")
        page.get_by_role("button", name="Create Account").click()
        page.get_by_placeholder("e.g., Aarav Sharma").fill("Playwright E2E Student")
        page.get_by_placeholder("student@university.edu").fill(email)
        page.get_by_placeholder("••••••••").fill("StrongPass123!")
        page.get_by_role("button", name="Register & Enter Workspace").click()
        page.get_by_text("Syllabus Coverage").wait_for(timeout=15000)
        page.get_by_text("Online").wait_for(timeout=10000)
        # Verify Advanced / Research is collapsed by default
        assert page.get_by_role("link", name="Agent Activity").count() == 0
        print("[1/10] Auth + Student Dashboard + Collapsed Research Nav verified")

        # 2. Syllabus Mapping (Hierarchical Unit accordions)
        page.get_by_role("link", name="Syllabus Mapping").click()
        page.get_by_placeholder("Subject Name (e.g., Ethical Hacking)").fill("Operating Systems")
        page.get_by_placeholder("Code (EH)").fill("OS")
        page.get_by_role("button", name="Create Subject").click()
        page.get_by_text("OS — Operating Systems").first.wait_for(timeout=10000)
        page.locator("textarea").fill(
            "UNIT 1: Deadlocks\nCoffman Conditions and Banker's Algorithm\nUNIT 2: Virtual Memory\nDemand Paging and Thrashing"
        )
        page.get_by_role("button", name="Parse Pasted Syllabus").click()
        page.get_by_text("Syllabus parsed into").wait_for(timeout=45000)
        unit1_btn = page.get_by_text("Unit 1: Deadlocks", exact=True).first
        unit1_btn.wait_for(timeout=15000)
        if page.get_by_text("Coffman Conditions and Banker's Algorithm").count() == 0:
            unit1_btn.click()
        page.get_by_text("Coffman Conditions and Banker's Algorithm").first.wait_for(timeout=10000)
        print("[2/10] Hierarchical Syllabus Mapping verified")

        # 3. Material Library + Live SSE Upload
        page.get_by_role("link", name="Material Library").click()
        page.get_by_text("Material Library & Hybrid OCR").wait_for(timeout=10000)
        page.locator("select option", has_text="OS — Operating Systems").wait_for(state="attached", timeout=10000)
        page.locator("select").select_option(label="OS — Operating Systems")
        page.locator('input[type="file"]').set_input_files(str(sample_file))
        page.get_by_text("pw_os_notes.txt").first.wait_for(timeout=5000)
        page.get_by_role("button", name="Ingest & Run 5-Agent Pipeline").click()
        page.get_by_text("Material extracted, classified, indexed, mapped, and planned.").wait_for(timeout=60000)
        print("[3/10] Live SSE document ingestion verified")

        # 4. Duplicate HITL Confirmation
        page.locator('input[type="file"]').set_input_files(str(sample_file))
        page.get_by_text("pw_os_notes.txt").first.wait_for(timeout=5000)
        page.get_by_role("button", name="Ingest & Run 5-Agent Pipeline").click()
        page.get_by_text("Human-in-the-Loop Duplicate Confirmation Required").wait_for(timeout=30000)
        page.get_by_role("button", name="Discard").first.click()
        page.get_by_text("Duplicate resolved as 'discard'.").wait_for(timeout=15000)
        print("[4/10] Duplicate HITL pause & Discard resume verified")

        # 5. Study Planner (Hierarchical + Views + Daily Budget)
        page.get_by_role("link", name="Study Planner").click()
        page.get_by_text("Coffman Conditions and Banker's Algorithm").first.wait_for(timeout=15000)
        page.get_by_role("button", name="Why?").first.click()
        page.get_by_text("Why prioritized now:").first.wait_for(timeout=5000)
        page.get_by_role("button", name="Mark Complete").first.click()
        page.get_by_text("Mastery updates through quizzes").wait_for(timeout=10000)
        print("[5/10] Hierarchical Study Planner verified")

        # 6. AI Study Assistant (formerly RAG Chatbot)
        page.get_by_role("link", name="AI Study Assistant").click()
        rag_input = page.get_by_placeholder("Ask a question from your study materials (e.g., What is CIA Triad?)...")
        rag_input.fill("What are the four Coffman conditions?")
        page.get_by_role("button", name="Ask").click()
        page.get_by_text("Mutual Exclusion").first.wait_for(timeout=30000)
        page.get_by_text("Grounded Answer").first.wait_for(timeout=10000)
        rag_input.fill("What is the Keynesian multiplier in macroeconomics?")
        page.get_by_role("button", name="Ask").click()
        page.get_by_text("Not Covered In Notes").first.wait_for(timeout=30000)
        print("[6/10] AI Study Assistant grounded Q&A and abstention verified")

        # 7. Quizzes (Subject -> Unit -> Topic cascading + Validation + Mastery feedback)
        page.get_by_role("link", name="Quizzes").click()
        page.locator("select").first.select_option(label="OS — Operating Systems")
        page.locator("input[type='number']").fill("1")
        page.get_by_role("button", name="Generate Quiz").click()
        page.locator("input[type='radio']").first.wait_for(timeout=60000)
        page.locator("input[type='radio']").first.check()
        page.get_by_role("button", name="Submit Quiz for Feedback").click()
        page.get_by_text("Score:").first.wait_for(timeout=60000)
        print("[7/10] Quiz generation, submission, and Mastery feedback verified")

        # 8. Smart Revision (5 Modes + Mermaid SVG Visual + SM-2 Review)
        page.get_by_role("link", name="Smart Revision").click()
        page.get_by_role("button", name="Key Concepts").click()
        page.get_by_text("Important Terminology").first.wait_for(timeout=20000)
        page.get_by_role("button", name="Visual Revision").click()
        page.locator("svg[id^='sm_mermaid_']").first.wait_for(timeout=20000)
        page.get_by_role("button", name="Flashcards").click()
        page.get_by_text("Recall Prompt").wait_for(timeout=20000)
        page.get_by_text("Click card to flip").click()
        page.get_by_role("button", name="Needs Revision").click()
        page.get_by_text("Flagged for revision").first.wait_for(timeout=10000)
        print("[8/10] Smart Revision 5-mode workspace, Mermaid SVG & SM-2 review verified")

        # 9. Progress + Collapsed Advanced / Research -> Agents & Models
        page.get_by_role("link", name="Progress Analytics").click()
        page.get_by_text("Topic-Level Separation Ledger").wait_for(timeout=10000)
        page.locator(".recharts-wrapper").first.wait_for(timeout=10000)

        page.get_by_role("button", name="Advanced / Research").click()
        page.get_by_role("link", name="Agent Activity").click()
        page.get_by_text("ProgressTrackingAgent").first.wait_for(timeout=10000)

        page.get_by_role("link", name="Model Performance").click()
        page.get_by_text("Academic Evaluation Scope:").wait_for(timeout=10000)
        page.locator(".recharts-wrapper").first.wait_for(timeout=10000)
        print("[9/10] Progress Charts, Collapsible Research Drawer, Agent Activity, Model Performance verified")

        # 10. Mobile Responsiveness + Sign Out
        page.set_viewport_size({"width": 390, "height": 844})
        page.get_by_role("button", name="Open navigation menu").wait_for(timeout=5000)
        scroll_w = page.evaluate("document.documentElement.scrollWidth")
        assert scroll_w <= 410, f"Horizontal overflow detected on mobile: scrollWidth={scroll_w}"
        page.get_by_role("button", name="Open navigation menu").click()
        page.get_by_role("button", name="Sign Out").click()
        page.get_by_text("Welcome back").wait_for(timeout=10000)
        print("[10/10] Mobile responsive drawer & Logout verified")

        if screenshot_dir:
            screenshot_dir.mkdir(parents=True, exist_ok=True)
        browser.close()

    assert not page_errors, f"Uncaught page errors: {page_errors}"
    assert not server_500s, f"HTTP >=500 errors: {server_500s}"
    print(f"E2E COMPLETE | console_errors={len(console_errors)} | page_errors={len(page_errors)} | 500s={len(server_500s)}")
    if console_errors:
        print("Console error samples:", console_errors[:5])


if __name__ == "__main__":
    run_e2e()
