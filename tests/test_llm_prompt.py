#!/usr/bin/env python3
import atexit
import sys
import time
from datetime import datetime
from pathlib import Path

def ts(label: str) -> None:
    print(f"{label} {datetime.now().astimezone().isoformat(timespec='milliseconds')}", flush=True)


ts("START")
atexit.register(lambda: ts("ATEXIT"))

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import get_vllm_model_name, send_prompt_with_vllm

ts("AFTER_IMPORTS")


def main() -> None:
    t0 = time.perf_counter()
    print("Resolving model from /v1/models ...", flush=True)
    t_model_start = time.perf_counter()
    model = get_vllm_model_name()
    t_model = time.perf_counter() - t_model_start

    prompt = """
    Context:
[source: 1_https_en_wikipedia_org_wiki_IEEE_Frank_Rosenblatt_Award.html]
Jump to content (Top) 1 Recipients 2 References 3 External links IEEE Frank Rosenblatt Award Português Edit links From Wikipedia, the free encyclopedia Science award This article needs additional citations for verification . Please help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed. Find sources: "IEEE Frank Rosenblatt Award" – news · newspapers · books · scholar · JSTOR ( July 2020 ) ( Learn how and when to remove this message ) IEEE Frank Rosenblatt Award Awarded for Outstanding contribution(s) to the advancement of the design, practice, techniques, or theory in biologically and linguistically motivated computational paradigms, including but not limited to neural networks, connectionist systems, evolutionary computation, fuzzy systems, and hybrid intelligent systems in which these paradigms are contained Presented by Institute of Electrical and Electronics Engineers First award 2004 Website IEEE Frank Rosenblatt Award The IEEE Frank Rosenblatt Award is a Technical Field Award established by the Institute of Electrical and Electronics Engineers Board of Directors in 2004. This award is presented for outstanding contributions to the advancement of the design, practice, techniques, or theory in biologically and linguistically motivated computational paradigms and systems, including neural networks, connectionist systems, evolutionary computation, fuzzy systems, and hybrid intelligent systems in which these paradigms are contained. The award may be presented to an individual, multiple recipients, or a team of up to three people. It is named for Frank Rosenblatt , creator of the perceptron . Recipients of this award receive a bronze medal, certificate, and honorarium. Recipients [ edit ] 2026: Andrew G. Barto & Richard S. Sutton 2025: Yaochu Jin 2024: Bernadette Bouchon-Meunier 2023: Marios Polycarpou 2022: Paul Werbos 2021: James M. Keller 2020: Xin Yao 2019: Erkki Oja [ 1 ] [ 2 ] 2018: Enrique H. Ruspini 2017: Stephen Grossberg 2016: Ronald R. Yager 2015: Marco Dorigo 2014: Geoffrey E. Hinton 2013: Terrence Sejnowski 2012: Vladimir Vapnik 2011: Hans-Paul Schwefel 2010: Michio Sugeno 2009: John J. Hopfield 2008: Teuvo Kohonen 2007: James C. Bezdek 2006: Lawrence J. Fogel References [ edit ] ^ "2019 IEEE Frank Rosenblatt Award" . ^ "Erkki Oja has been awarded the Frank Rosenblatt Award for his achievements in artificial intelligence research | Aalto University" . External links [ edit ] IEEE Frank Rosenblatt Award page at IEEE Computational Intelligence Society List of IEEE Frank Rosenblatt Award recipients v t e IEEE awards Medals Medal of Honor Edison Medal (career achievement) Founders Medal Alexander Graham Bell Medal (communications and networking) Medal for Environmental and Safety Technologies Richard W. Hamming Medal (information technology) Medal for Innovations in Healthcare Technology Jack S. Kilby Signal Processing Medal IEEE/RSE James Clerk Maxwell Medal (electrical engineering) James H. Mulligan Jr. Education Medal Jun-ichi Nishizawa Medal (materials science and device technologies) Robert N. Noyce Medal (microelectronics) Dennis J. Picard Medal for Radar Technologies and Applications Medal in Power Engineering Simon Ramo Medal (systems engineering) John von Neumann Medal (computing) Lamme Medal (electrical or electronic power apparatus or systems, 1928–2002) Heinrich Hertz Medal (electromagnetics, 1988–2001) Medal for Engineering Excellence (1988–2004) Technical field awards Biomedical Engineering Award Cledo Brunetti Award (nanotechnology and miniaturization) Control Systems Award Electromagnetics Award Rao R. Tummala Electronics Packaging Award Fourier Award for Signal Processing James L. Flanagan Speech and Audio Processing Award Andrew S. Grove Award (solid-state technology) Herman Halperin Electric Transmission and Distribution Award Masaru Ibuka Consumer Electronics Award Innovation in Societal Infrastructure Award Internet Award Reynold B. Johnson Data Storage Device Technology Award Reynold B. Johnson Information Storage Systems Award Richard Harold Kaufmann Award (industrial systems engineering) Joseph F. Keithley Award in Instrumentation and Measurement Gustav Robert Kirchhoff Award (electronic circuits and systems) Leon K. Kirchmayer Graduate Teaching Award Computer Science and Engineering Undergraduate Teaching Award Koji Kobayashi Computers and Communications Award William E. Newell Power Electronics Award Lotfi A. Zadeh Award for Emerging Technologies (emerging technologies) Donald O. Pederson Award in Solid-State Circuits Frederik Philips Award (R&D management) Photonics Award Emanuel R. Piore Award (information processing systems) Judith A. Resnik Award (space engineering) Robotics and Automation Award Frank Rosenblatt Award (computational paradigms) Charles Proteus Steinmetz Award (standardization) Marie Sklodowska-Curie Award (nuclear and plasma engineering) Eric E. Sumner Award (communications technology) Undergraduate Teaching Award Nikola Tesla Award (power) Kiyo Tomiyasu Award (mid-career contributions) Transportation Technologies Award David Sarnoff Award (electronics, 1959–2016) Other IEEE-level awards Honorary Membership Corporate Innovation Recognition Richard M. Emberson Award (service to technical objectives of IEEE) Haraden Pratt Award (service to IEEE) Centennial Medal (1984 commemorative) W.R.G. Baker Award (outstanding paper, 1957–2015) Donald G. Fink Prize Paper Award (1981–2016) Ernst Weber Engineering Leadership Recognition (1986–2016) Society-level awards Taylor L. Booth Education Award ( Computer Society ) Seymour Cray Computer Engineering Award (Computer Society) Eckert–Mauchly Award (Computer Society and ACM ) Computer Entrepreneur Award (Computer Society) Computer Pioneer Award (Computer Society) Sidney Fernbach Award (Computer Society) Harry H. Goode Memorial Award (Computer Society) Tsutomu Kanai Award (Computer Society) Ken Kennedy Award (Computer Society and ACM) Knuth Prize (Computer Society and ACM SIGACT ) W. Wallace McDowell Award (Computer Society) Harlan D. Mills Award (Computer Society) Software Process Achievement Award (Computer Society and SEI ) J. J. Ebers Award ( Electron Devices Society ) Claude E. Shannon Award ( Information Theory Society ) Erwin Marx Award ( Nuclear and Plasma Sciences Society ) John Tyndall Award ( Photonics Society and OSA ) This science awards article is a stub . You can help Wikipedia by adding missing information . v t e Categories : IEEE technical field awards Science award stubs Hidden categories: Articles with short description Short description is different from Wikidata Articles needing additional references from July 2020 All articles needing additional references All stub articles

Question:
Who received the IEEE Frank Rosenblatt Award in 2010?
    """
    print(f"Model resolved: {model} (took {t_model:.2f}s)", flush=True)
    print("Submitting chat completion ...", flush=True)
    t_gen_start = time.perf_counter()
    response = send_prompt_with_vllm(
        prompt=prompt,
        model=model,
        temperature=0.0,
        max_tokens=1000,
    )
    t_gen = time.perf_counter() - t_gen_start
    t_total = time.perf_counter() - t0

    print(f"Model: {model}")
    print(f"Timing: model_lookup_s={t_model:.2f} completion_s={t_gen:.2f} total_s={t_total:.2f}")
    print("Prompt:")
    print(prompt)
    print("\nResponse:")
    print(response)
    ts("BEFORE_EXIT")


if __name__ == "__main__":
    main()
