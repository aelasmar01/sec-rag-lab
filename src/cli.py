import typer

app = typer.Typer(help="SecRAG Lab CLI")


@app.command("status")
def status() -> None:
    """Show CLI status."""
    typer.echo("SecRAG CLI is installed.")


def run() -> None:
    app()


if __name__ == "__main__":
    run()
