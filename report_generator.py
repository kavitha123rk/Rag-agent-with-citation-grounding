import csv
import io


def generate_evaluation_report(evaluated_answers):

    output = io.StringIO()

    writer = csv.writer(output)

    writer.writerow([
        "Answer Number",
        "Document",
        "Citation Coverage (%)",
        "Context Overlap (%)",
        "Retrieved Passages",
        "Answer"
    ])

    for index, item in enumerate(
        evaluated_answers,
        start=1
    ):

        metrics = item["metrics"]

        writer.writerow([
            index,
            item["document"],
            metrics["citation_coverage"],
            metrics["context_overlap"],
            metrics["retrieved_passages"],
            item["answer"]
        ])

    return output.getvalue()