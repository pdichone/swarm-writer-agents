import re


def parse_into_sections(text: str):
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
            if re.match(r"^[A-Z][A-Za-z\s\-]{1,40}$", first) and len(first.split()) <= 4:
                header = first
                body = "\n".join(b.splitlines()[1:]).strip()
            else:
                header = None
                body = b

        sections.append((header, body))

    return sections


sample = '''Based on the provided information, here are my final recommendations:\n\nRecommendation:\n\n1. Invite Juan Jose Carin for an interview: The screening report highlights his relevant experience and skills, making him a strong candidate. A comprehensive interview will help assess his cultural fit, address concerns about his education level and field, domain expertise, and technical skills.\n2. Provide additional training or upskilling opportunities: To bridge any skill gaps, offer Carin training or courses to enhance his proficiency in cloud computing, DevOps, and other areas that may require additional development.\n3. Research his domain expertise: Investigate Carin's area of specialization and explore potential opportunities for growth within the organization.\n\nNext Steps:\n\n1. Schedule an interview with Juan Jose Carin to discuss his experience, skills, and cultural fit.\n2. Provide Carin with a skills assessment report highlighting areas where he excels and those that require improvement.\n3. Research and assess Carin's domain expertise to determine potential opportunities for growth within the organization.\n\nRecommendation Summary:\n\nJuan Jose Carin appears to be a strong candidate with relevant experience and skills. However, further investigation is necessary to address concerns regarding his education level and field, domain expertise, and technical skills. By inviting him for an interview, providing additional training or upskilling opportunities, and researching his domain expertise, you can make an informed decision about his candidacy and determine whether he is the best fit for your organization.\n\nKey Takeaways:\n\n* Carin's education level and field are not explicitly stated, which may be a concern.\n* His domain expertise is limited, with no clear indication of his area of specialization.\n* Some of his technical skills, such as EViews and Demetra+, are outdated.\n* Carin has relevant experience in data analysis, machine learning, and statistics, making him a strong candidate.\n\nBy addressing these concerns and conducting a thorough evaluation, you can make an informed decision about Carin's candidacy and determine whether he is the best fit for your organization.\n'''

sections = parse_into_sections(sample)
for i, (h, b) in enumerate(sections, 1):
    print(f"--- Section {i} ---")
    print("Header:", repr(h))
    print("Body:")
    print(b)
    print()
