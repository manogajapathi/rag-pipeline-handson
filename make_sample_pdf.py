"""
Generates a small sample syllabus PDF so the hands-on steps run
out-of-the-box. Replace data/arunai-aiml-syllabus.pdf with your real
syllabus file before presenting -- this is only a stand-in so
attendees who forget the shared link can still follow along.
"""
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak

UNITS = [
    (
        "Unit 1 - Introduction to Data Structures",
        "Covers arrays, linked lists, stacks, and queues. Recommended reference: "
        "'Data Structures and Algorithms in C++' by Mark Allen Weiss, Pearson, "
        "4th Edition. Includes weekly lab practicals implementing each structure. "
        "A free companion resource, 'Think Data Structures: Algorithms and "
        "Information Retrieval in Java' by Allen B. Downey, is also recommended "
        "for extra practice -- it is released under a Creative Commons license "
        "and freely downloadable from the author's site.",
    ),
    (
        "Unit 2 - Trees and Graphs",
        "Binary trees, BSTs, heaps, graph traversal (BFS/DFS), and shortest-path "
        "algorithms. Lab practicals required; submit via the course portal.",
    ),
    (
        "Unit 3 - Sorting and Searching",
        "Comparison-based sorts (quicksort, mergesort, heapsort), linear vs binary "
        "search, and complexity analysis using Big-O notation. Two lab sessions, "
        "no final exam component.",
    ),
    (
        "Unit 4 - Operating Systems Fundamentals",
        "Processes, threads, scheduling algorithms, and memory management. "
        "Reference: 'Operating System Concepts' by Silberschatz, Galvin, Gagne, "
        "Wiley, 10th Edition. This unit includes practicals on process scheduling "
        "simulations, run in the OS lab on Fridays.",
    ),
    (
        "Unit 5 - DevOps Foundations",
        "Introduces CI/CD pipelines, containerization with Docker, and basic "
        "orchestration concepts. Recommended reference book: 'The DevOps Handbook' "
        "by Gene Kim, Patrick Debois, John Willis, and Jez Humble. No formal exam; "
        "graded via a capstone deployment project.",
    ),
]

doc = SimpleDocTemplate("data/arunai-aiml-syllabus.pdf", pagesize=letter)
styles = getSampleStyleSheet()
story = [
    Paragraph("AI/ML Program - Core Syllabus (Sample)", styles["Title"]),
    Spacer(1, 20),
]

for title, body in UNITS:
    story.append(Paragraph(title, styles["Heading2"]))
    story.append(Spacer(1, 8))
    story.append(Paragraph(body, styles["Normal"]))
    story.append(PageBreak())

doc.build(story)
print("Wrote data/arunai-aiml-syllabus.pdf")
