# Streamlit Web Application
import streamlit as st
import asyncio
import os
import json
import re
from datetime import datetime
from pathlib import Path
import ollama
from streamlit_option_menu import option_menu
from agents.orchestrator import OrchestratorAgent
from utils.logger import setup_logger
from utils.exceptions import ResumeProcessingError

# Configure Streamlit page
st.set_page_config(
    page_title="AI Recruiter Agency",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize logger
logger = setup_logger()

# Custom CSS
st.markdown(
    """
    <style>
        .stProgress .st-bo {
            background-color: #00a0dc;
        }
        .success-text {
            color: #00c853;
        }
        .warning-text {
            color: #ffd700;
        }
        .error-text {
            color: #ff5252;
        }
        .st-emotion-cache-1v0mbdj.e115fcil1 {
            border: 1px solid #ddd;
            border-radius: 10px;
            padding: 20px;
        }
    </style>
""",
    unsafe_allow_html=True,
)


async def process_resume(file_path: str) -> dict:
    """Process resume through the AI recruitment pipeline"""
    try:
        orchestrator = OrchestratorAgent()
        resume_data = {
            "file_path": file_path,
            "submission_timestamp": datetime.now().isoformat(),
        }
        return await orchestrator.process_application(resume_data)
    except Exception as e:
        logger.error(f"Error processing resume: {str(e)}")
        raise


def save_uploaded_file(uploaded_file) -> str:
    """Save uploaded file and return the file path"""
    try:
        # Create uploads directory if it doesn't exist
        save_dir = Path("uploads")
        save_dir.mkdir(exist_ok=True)

        # Generate unique filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_path = save_dir / f"resume_{timestamp}_{uploaded_file.name}"

        # Save the file
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        return str(file_path)
    except Exception as e:
        st.error(f"Error saving file: {str(e)}")
        raise


def _extract_message_text(report) -> str:
    """Normalize different model response shapes into plain text."""
    # If dict-like response from model
    if isinstance(report, dict):
        if "message" in report and "content" in report["message"]:
            text = report["message"]["content"]
            return _unescape_text(text)
        if "content" in report:
            text = report["content"]
            return _unescape_text(text)
        try:
            return json.dumps(report, indent=2)
        except Exception:
            return str(report)

    # If it's a string containing a Message(...) representation,
    # try to extract the inner content=... value and unescape sequences
    if isinstance(report, str):
        m = re.search(r"content=(?P<q>[\'\"])(?P<text>.*?)(?P=q)(?:,\s*thinking|\)\s*$)", report, re.S)
        if m:
            text = m.group("text").strip()
        else:
            text = report

        return _unescape_text(text)


def _unescape_text(text: str) -> str:
    """Safely unescape common escape sequences in model output.

    Handles cases where the model returned a JSON/string with literal
    backslash escapes (e.g. "\n" in the text). Attempts a few
    passes of unicode_escape decoding and literal replace to handle
    double-escaped inputs.
    """
    if not isinstance(text, str):
        try:
            text = str(text)
        except Exception:
            return ""

    out = text
    # If the text contains explicit literal backslash sequences, unescape them.
    for _ in range(3):
        if "\\n" in out or "\\t" in out or "\\u" in out:
            # First, replace common visible escapes
            out = out.replace("\\n", "\n").replace("\\t", "\t")
            try:
                out = bytes(out, "utf-8").decode("unicode_escape")
            except Exception:
                # If decoding fails, stop attempting further unicode escapes
                break
        else:
            break

    # Trim and return
    return out.strip()

    return str(report)


def _summarize_for_ui(text: str, max_bullets: int = 5) -> str:
    """Create a concise, user-friendly summary from model text.

    Heuristics used:
    - Split by double-newline paragraphs and pick numbered or titled sections as bullets.
    - If no structured sections found, take the first 2-3 sentences as summary.
    """
    if not text:
        return "No screening information available."

    # Normalize whitespace
    text = text.strip()

    # Split into paragraphs
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    bullets = []
    for p in paras:
        # Prefer numbered items and short headings
        if re.match(r"^\d+\.", p) or re.match(r"^[A-Z][A-Za-z\s]{2,30}:$", p.splitlines()[0] + ("" if len(p.splitlines())==1 else "")):
            first_line = p.splitlines()[0]
            bullets.append(first_line)
        else:
            # If paragraph looks like a short list or starts with a dash or star
            if p.startswith("-") or p.startswith("*") or len(p.splitlines()) <= 2:
                first_line = p.splitlines()[0]
                bullets.append(first_line)

        if len(bullets) >= max_bullets:
            break

    if bullets:
        return "\n" + "\n".join([f"- {b}" for b in bullets[:max_bullets]])

    # Fallback: take first 2 sentences
    sents = re.split(r"(?<=[.!?])\s+", text)
    short = " ".join(sents[:3])
    return short


def _model_summarize(text: str, max_bullets: int = 3) -> str:
    """Ask the local Ollama model to create a concise bullet summary.

    Returns the model's text or an error message on failure.
    """
    if not text:
        return "No text to summarize."

    prompt = (
        f"You are a helpful assistant for hiring managers.\n"
        f"Summarize the following screening/report text into {max_bullets} concise bullet points. "
        "Keep each bullet action-oriented and short. Return ONLY the bullets.\n\n"
        f"Text:\n{text}"
    )

    try:
        resp = ollama.chat(
            model="llama3.2",
            messages=[{"role": "user", "content": prompt}],
        )
        return _extract_message_text(resp)
    except Exception as e:
        return f"Model summarization failed: {e}"


def _parse_into_sections(text: str):
    """Split a free-form report into (header, body) sections.

    Heuristics:
    - Split on two-or-more newlines into blocks
    - If the first line of a block matches a known header (like 'Summary', 'Next Steps'), treat it as the header
    - Otherwise the block becomes an unnamed body section
    Returns a list of (header_or_None, body_text)
    """
    if not text:
        return []

    blocks = [b.strip() for b in re.split(r"\n\s*\n+", text) if b.strip()]
    known_heads = [
        "summary",
        "recommendation",
        "next steps",
        "rating breakdown",
        "conclusion",
        "additional comments",
        "screening report details",
        "qualification alignment",
        "experience relevance",
        "key takeaways",
        "submission status",
    ]

    sections = []
    for b in blocks:
        first = b.splitlines()[0].strip()
        header = None
        for h in known_heads:
            if re.match(rf"(?i)^{re.escape(h)}\b", first):
                header = first
                body = "\n".join(b.splitlines()[1:]).strip()
                break

        if header is None:
            # If block starts with a short capitalized word that looks like a header, use it
            if re.match(r"^[A-Z][A-Za-z\s\-]{1,40}$", first) and len(first.split()) <= 4:
                header = first
                body = "\n".join(b.splitlines()[1:]).strip()
            else:
                header = None
                body = b

        sections.append((header, body))

    return sections


def _render_sections_to_streamlit(sections):
    """Render parsed (header, body) sections into Streamlit with nice formatting."""
    if not sections:
        st.markdown("No detailed report available.")
        return

    for header, body in sections:
        # Sanitize header: remove surrounding markdown bold/asterisks and trailing colons
        if header:
            # remove **bold** markers and any leading/trailing asterisks
            hdr = re.sub(r"\*\*(.*?)\*\*", r"\1", header)
            hdr = re.sub(r"^\*+|\*+$", "", hdr).strip()
            hdr = hdr.rstrip(":")
            # Render as subheader
            st.subheader(hdr)

        if not body:
            continue

        # Normalize common list markers in the body: convert '* ' to '- ' so markdown renders lists
        body = re.sub(r"(?m)^\s*\*\s+", "- ", body)

        # Break body lines
        lines = [l.rstrip() for l in re.split(r"\n", body) if l.strip()]

        # If lines look like a rating breakdown (contain ':' and '%'), format as bold key: value
        if all((":" in l or re.search(r"\d+%", l)) for l in lines) and len(lines) <= 12:
            for l in lines:
                if ":" in l:
                    k, v = l.split(":", 1)
                    st.markdown(f"- **{k.strip()}:** {v.strip()}")
                else:
                    st.markdown(f"- {l}")

        # Numbered or bulleted lists
        elif any(re.match(r"^\d+[\.)]\s+", l) or re.match(r"^[-\u2022]", l) for l in lines):
            for l in lines:
                clean = re.sub(r"^\d+[\.)]\s*", "", l)
                clean = re.sub(r"^[-\u2022]\s*", "", clean)
                # Use st.markdown so nested markdown (bold) in the list items is rendered
                st.markdown(f"- {clean}")

        # Short multiple-line paragraphs -> render as bullets for readability
        elif len(lines) > 1 and all(len(l) < 150 for l in lines):
            for l in lines:
                st.markdown(f"- {l}")

        else:
            # Render full paragraph using markdown so **bold** is interpreted
            st.markdown(body)


def main():
    # Sidebar navigation
    with st.sidebar:
        st.image(
            "https://img.icons8.com/resume",
            width=50,
        )
        st.title("AI Recruiter Agency")
        selected = option_menu(
            menu_title="Navigation",
            options=["Upload Resume", "About"],
            icons=["cloud-upload", "info-circle"],
            menu_icon="cast",
            default_index=0,
        )

    if selected == "Upload Resume":
        st.header("📄 Resume Analysis")
        st.write("Upload a resume to get AI-powered insights and job matches.")

        uploaded_file = st.file_uploader(
            "Choose a PDF resume file",
            type=["pdf"],
            help="Upload a PDF resume to analyze",
        )

        if uploaded_file:
            try:
                with st.spinner("Saving uploaded file..."):
                    file_path = save_uploaded_file(uploaded_file)

                st.info("Resume uploaded successfully! Processing...")

                # Create placeholder for progress bar
                progress_bar = st.progress(0)
                status_text = st.empty()

                # Process resume
                try:
                    status_text.text("Analyzing resume...")
                    progress_bar.progress(25)

                    # Run analysis asynchronously
                    result = asyncio.run(process_resume(file_path))

                    if result["status"] == "completed":
                        progress_bar.progress(100)
                        status_text.text("Analysis complete!")

                        # Display results in tabs
                        tab1, tab2, tab3, tab4 = st.tabs(
                            [
                                "📊 Analysis",
                                "💼 Job Matches",
                                "🎯 Screening",
                                "💡 Recommendation",
                            ]
                        )

                        with tab1:
                            st.subheader("Skills Analysis")
                            # Render a user-friendly summary instead of raw JSON
                            analysis = result["analysis_results"]["skills_analysis"]
                            def _format_analysis(a: dict) -> str:
                                parts = []
                                skills = a.get("technical_skills") or []
                                years = a.get("years_of_experience")
                                edu = a.get("education") or {}
                                level = a.get("experience_level")
                                achievements = a.get("key_achievements") or []
                                domains = a.get("domain_expertise") or []

                                # High-level sentence
                                if years and years > 0:
                                    parts.append(f"Estimated experience: {years} year{'s' if years != 1 else ''} ({level}).")
                                else:
                                    parts.append(f"Estimated experience: {level}.")

                                # Education
                                edu_level = edu.get("level", "Unknown")
                                edu_field = edu.get("field", "Unknown")
                                parts.append(f"Education: {edu_level} in {edu_field}.")

                                # Skills
                                if skills:
                                    parts.append("Top technical skills: " + ", ".join(skills))
                                else:
                                    parts.append("No clear technical skills were detected in the resume.")

                                # Domain expertise
                                if domains:
                                    parts.append("Domain expertise: " + ", ".join(domains))

                                # Achievements
                                if achievements:
                                    parts.append("Key achievements include: " + "; ".join(achievements))

                                return "\n\n".join(parts)

                            user_friendly = _format_analysis(analysis)
                            st.markdown(user_friendly)
                            st.metric(
                                "Confidence Score",
                                f"{result['analysis_results']['confidence_score']:.0%}",
                            )

                        with tab2:
                            st.subheader("Matched Positions")
                            if not result["job_matches"]["matched_jobs"]:
                                st.warning("No suitable positions found.")

                            seen_titles = (
                                set()
                            )  # Track seen job titles to avoid duplicates

                            for job in result["job_matches"]["matched_jobs"]:
                                if job["title"] in seen_titles:
                                    continue
                                seen_titles.add(job["title"])

                                with st.container():
                                    col1, col2, col3 = st.columns([2, 1, 1])
                                    with col1:
                                        st.write(f"**{job['title']}**")
                                    with col2:
                                        st.write(
                                            f"Match: {job.get('match_score', 'N/A')}"
                                        )
                                    with col3:
                                        st.write(f"📍 {job.get('location', 'N/A')}")
                                st.divider()

                        with tab3:
                            st.subheader("Screening Results")
                            st.metric(
                                "Screening Score",
                                f"{result['screening_results']['screening_score']}%",
                            )

                            # Clean and display screening report in user-friendly text.
                            screening_report = result["screening_results"].get(
                                "screening_report"
                            )

                            friendly_text = _extract_message_text(screening_report)
                            # Parse into sections and render nicely
                            sections = _parse_into_sections(friendly_text)
                            _render_sections_to_streamlit(sections)

                            # Optional model-based summarization (user opt-in)
                            if st.checkbox("Generate concise bullets using model", key="screening_model_sum"):
                                with st.spinner("Summarizing with model..."):
                                    model_summary = _model_summarize(friendly_text, max_bullets=4)
                                st.markdown("**Model summary:**")
                                st.markdown(model_summary)

                            # Provide raw debugging view in an expander
                            with st.expander("Show raw screening report (debug)"):
                                st.code(str(screening_report))

                        with tab4:
                            st.subheader("Final Recommendation")

                            # Extract recommendation text and a numeric score if present
                            rec = result["final_recommendation"].get("final_recommendation")
                            rec_text = _extract_message_text(rec)

                            # Try to extract an explicit numeric score from the recommendation text
                            score_match = re.search(r"(Recommendation score|Recommendation score:|Recommendation score\s*)[:\-]?\s*(\d{1,2})\\/?100|\b(\d{1,2})/10\b", rec_text, re.I)
                            rec_score = None
                            if score_match:
                                # Prefer /10 style if present
                                if score_match.group(3):
                                    try:
                                        rec_score = int(score_match.group(3))
                                    except Exception:
                                        rec_score = None
                                else:
                                    try:
                                        rec_score = int(score_match.group(2))
                                    except Exception:
                                        rec_score = None

                            # Fallback: look for 'Recommendation score: X/10' pattern
                            if rec_score is None:
                                m2 = re.search(r"(\d{1,2})/10", rec_text)
                                if m2:
                                    try:
                                        rec_score = int(m2.group(1))
                                    except Exception:
                                        rec_score = None

                            # Friendly summary and sections
                            rec_summary = _summarize_for_ui(rec_text, max_bullets=4)

                            # Top-line: score badge + concise summary
                            colA, colB = st.columns([1, 4])
                            with colA:
                                if rec_score is not None:
                                    if rec_score >= 8:
                                        badge_color = "#00c853"
                                    elif rec_score >= 5:
                                        badge_color = "#ffd700"
                                    else:
                                        badge_color = "#ff5252"

                                    st.markdown(
                                        f"<div style='display:flex;align-items:center;gap:10px'>"
                                        f"<div style='background:{badge_color};color:#fff;padding:12px 18px;border-radius:999px;font-weight:700'>"
                                        f"{rec_score}/10</div>"
                                        f"</div>",
                                        unsafe_allow_html=True,
                                    )
                                else:
                                    st.markdown("**Recommendation score:** N/A")

                            with colB:
                                st.markdown("**Summary:**")
                                st.markdown(rec_summary or "No concise recommendation available.")

                            st.markdown("---")

                            # Parse sections and render them cleanly
                            sections = _parse_into_sections(rec_text)
                            _render_sections_to_streamlit(sections)

                            # Optional model summarization for the recommendation
                            if st.checkbox("Model summarize recommendation", key="rec_model_sum"):
                                with st.spinner("Summarizing recommendation..."):
                                    rec_model_summary = _model_summarize(rec_text, max_bullets=4)
                                st.markdown("**Model recommendation (bullets):**")
                                st.markdown(rec_model_summary)

                            with st.expander("Show raw recommendation (debug)"):
                                st.code(str(rec))

                        # Save results
                        output_dir = Path("results")
                        output_dir.mkdir(exist_ok=True)
                        output_file = (
                            output_dir
                            / f"analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
                        )

                        with open(output_file, "w") as f:
                            f.write(str(result))

                        st.success(f"Results saved to: {output_file}")

                    else:
                        st.error(
                            f"Process failed at stage: {result['current_stage']}\n"
                            f"Error: {result.get('error', 'Unknown error')}"
                        )

                except Exception as e:
                    st.error(f"Error processing resume: {str(e)}")
                    logger.error(f"Processing error: {str(e)}", exc_info=True)

                finally:
                    # Cleanup uploaded file
                    try:
                        os.remove(file_path)
                    except Exception as e:
                        logger.error(f"Error removing temporary file: {str(e)}")

            except Exception as e:
                st.error(f"Error handling file upload: {str(e)}")
                logger.error(f"Upload error: {str(e)}", exc_info=True)

    elif selected == "About":
        st.header("About AI Recruiter Agency")
        st.write(
            """
        Welcome to AI Recruiter Agency, a cutting-edge recruitment analysis system powered by:
        
        - **Ollama (llama3.2)**: Advanced language model for natural language processing
        - **Swarm Framework**: Coordinated AI agents for specialized tasks
        - **Streamlit**: Modern web interface for easy interaction
        
        Our system uses specialized AI agents to:
        1. 📄 Extract information from resumes
        2. 🔍 Analyze candidate profiles
        3. 🎯 Match with suitable positions
        4. 👥 Screen candidates
        5. 💡 Provide detailed recommendations
        
        Upload a resume to experience AI-powered recruitment analysis!
        """
        )


if __name__ == "__main__":
    main()


# == Command Line Interface (CLI) ==
# == to run use: python3 app.py resumes/sample_resume.pdf ==
# import asyncio
# import os
# import sys
# from datetime import datetime
# from rich.console import Console
# from rich.panel import Panel
# from rich.progress import Progress, SpinnerColumn, TextColumn
# from rich.table import Table
# from agents.orchestrator import OrchestratorAgent
# from utils.logger import setup_logger
# from utils.exceptions import ResumeProcessingError

# # Initialize Rich console for beautiful CLI output
# console = Console()
# logger = setup_logger()


# async def process_resume(file_path: str) -> None:
#     """Process a resume through the AI recruitment pipeline"""
#     try:
#         # Validate input file
#         if not os.path.exists(file_path):
#             raise FileNotFoundError(f"Resume not found at {file_path}")

#         if not file_path.lower().endswith(".pdf"):
#             raise ValueError("Please provide a PDF resume file")

#         logger.info(f"Starting recruitment process for: {os.path.basename(file_path)}")

#         # Display welcome banner
#         console.print(
#             Panel.fit(
#                 "[bold blue]AI Recruitment Agency[/bold blue]\n"
#                 "[dim]Powered by Ollama (llama2) and Swarm Framework[/dim]",
#                 border_style="blue",
#             )
#         )

#         # Initialize orchestrator
#         orchestrator = OrchestratorAgent()

#         # Prepare resume data
#         resume_data = {
#             "file_path": file_path,
#             "submission_timestamp": datetime.now().isoformat(),
#         }

#         # Process with progress indication
#         with Progress(
#             SpinnerColumn(),
#             TextColumn("[progress.description]{task.description}"),
#             console=console,
#         ) as progress:
#             task = progress.add_task("[cyan]Processing resume...", total=None)
#             result = await orchestrator.process_application(resume_data)
#             progress.update(task, completed=True)

#         if result["status"] == "completed":
#             logger.info("Resume processing completed successfully")

#             # Create results table
#             table = Table(
#                 title="Analysis Summary", show_header=True, header_style="bold magenta"
#             )
#             table.add_column("Category", style="cyan")
#             table.add_column("Details", style="white")

#             # Add analysis results
#             table.add_row(
#                 "Skills Analysis", str(result["analysis_results"]["skills_analysis"])
#             )
#             table.add_row(
#                 "Confidence Score",
#                 f"{result['analysis_results']['confidence_score']:.2%}",
#             )

#             console.print("\n", table)

#             # Display job matches
#             matches_table = Table(
#                 title="Job Matches", show_header=True, header_style="bold green"
#             )
#             matches_table.add_column("Position", style="cyan")
#             matches_table.add_column("Match Score", style="white")
#             matches_table.add_column("Location", style="white")

#             for job in result["job_matches"]["matched_jobs"]:
#                 matches_table.add_row(
#                     job["title"],
#                     f"{job.get('match_score', 'N/A')}",
#                     job.get("location", "N/A"),
#                 )

#             console.print("\n", matches_table)

#             # Display screening results
#             console.print(
#                 Panel(
#                     f"[bold]Screening Score:[/bold] {result['screening_results']['screening_score']}%\n\n"
#                     f"{result['screening_results']['screening_report']}",
#                     title="Screening Results",
#                     border_style="green",
#                 )
#             )

#             # Display final recommendation
#             console.print(
#                 Panel(
#                     result["final_recommendation"]["final_recommendation"],
#                     title="Final Recommendation",
#                     border_style="blue",
#                 )
#             )

#             # Save results to file
#             output_dir = "results"
#             if not os.path.exists(output_dir):
#                 os.makedirs(output_dir)

#             output_file = os.path.join(
#                 output_dir, f"analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
#             )

#             with open(output_file, "w") as f:
#                 f.write("AI Recruitment Analysis Results\n")
#                 f.write("=" * 50 + "\n\n")
#                 f.write(f"Resume: {os.path.basename(file_path)}\n")
#                 f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
#                 f.write("Analysis Summary\n")
#                 f.write("-" * 20 + "\n")
#                 f.write(
#                     f"Skills Analysis: {result['analysis_results']['skills_analysis']}\n"
#                 )
#                 f.write(
#                     f"Confidence Score: {result['analysis_results']['confidence_score']:.2%}\n\n"
#                 )
#                 f.write("Job Matches\n")
#                 f.write("-" * 20 + "\n")
#                 for job in result["job_matches"]["matched_jobs"]:
#                     f.write(f"\nPosition: {job['title']}\n")
#                     f.write(f"Match Score: {job.get('match_score', 'N/A')}\n")
#                     f.write(f"Location: {job.get('location', 'N/A')}\n")
#                 f.write("\nScreening Results\n")
#                 f.write("-" * 20 + "\n")
#                 f.write(f"Score: {result['screening_results']['screening_score']}%\n")
#                 f.write(
#                     f"Report: {result['screening_results']['screening_report']}\n\n"
#                 )
#                 f.write("Final Recommendation\n")
#                 f.write("-" * 20 + "\n")
#                 f.write(str(result["final_recommendation"]["final_recommendation"]))

#             console.print(f"\n[green]✓[/green] Results saved to: {output_file}")

#         else:
#             error_msg = f"Process failed at stage: {result['current_stage']}"
#             if "error" in result:
#                 error_msg += f"\nError: {result['error']}"
#             logger.error(error_msg)
#             console.print(f"\n[red]✗[/red] {error_msg}")

#     except FileNotFoundError as e:
#         logger.error(f"File error: {str(e)}")
#         console.print(f"[red]Error:[/red] {str(e)}")
#     except ValueError as e:
#         logger.error(f"Validation error: {str(e)}")
#         console.print(f"[red]Error:[/red] {str(e)}")
#     except ResumeProcessingError as e:
#         logger.error(f"Processing error: {str(e)}")
#         console.print(f"[red]Error:[/red] {str(e)}")
#     except Exception as e:
#         logger.error(f"Unexpected error: {str(e)}", exc_info=True)
#         console.print(f"[red]✗ An unexpected error occurred:[/red] {str(e)}")


# def main():
#     """Main entry point for the AI recruitment system"""
#     import argparse

#     parser = argparse.ArgumentParser(
#         description="AI Recruitment Agency - Resume Processing System",
#         formatter_class=argparse.RawDescriptionHelpFormatter,
#         epilog="""
# Examples:
#     python main.py path/to/resume.pdf
#     python main.py --help
#         """,
#     )

#     parser.add_argument("resume_path", help="Path to the PDF resume file to process")

#     parser.add_argument("--verbose", action="store_true", help="Enable verbose output")

#     args = parser.parse_args()

#     if args.verbose:
#         console.print("[yellow]Running in verbose mode[/yellow]")

#     try:
#         asyncio.run(process_resume(args.resume_path))
#     except KeyboardInterrupt:
#         console.print("\n[yellow]Process interrupted by user[/yellow]")
#         sys.exit(1)


# if __name__ == "__main__":
#     main()
