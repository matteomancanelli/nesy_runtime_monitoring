"""Write derived lifetime and corrected Pareto CSVs without changing raw evidence."""

from paper_cpu_tables import write_derived

if __name__ == "__main__":
    write_derived()
    print("Wrote results/paper_cpu/{cold_start,pareto}.csv")
