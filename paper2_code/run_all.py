"""Regenerate every Paper-2 output from data/raw (Prompts 1-5) and run the unit checks."""
import run_p1, run_p2, run_p3, run_p4, run_p5, run_p5b, checks, eci_report

if __name__ == "__main__":
    checks.main()
    run_p1.main(); run_p2.main(); run_p3.main(); eci_report.main(); run_p4.main(); run_p5.main(); run_p5b.main()
    print("all outputs regenerated in output/")
