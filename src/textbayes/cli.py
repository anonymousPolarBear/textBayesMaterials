from __future__ import annotations

from pathlib import Path

import click
import yaml

from .experiment import run_experiment
from .plotting import plot_paper_table


@click.group()
def main() -> None:
    """Run textBayes experiments and plotting utilities."""


@main.command("run")
@click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path), required=True)
def run_command(config_path: Path) -> None:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    summary = run_experiment(config)
    click.echo(f"Wrote results to {config['output']}")
    click.echo(f"accuracy={summary['accuracy']:.4f} beta_q={summary['beta_q']:.4f} interval=[{summary['lower']:.4f}, {summary['upper']:.4f}]")


@main.command("plot-paper")
@click.option("--input", "input_path", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--output-dir", type=click.Path(path_type=Path), default=Path("figures/generated"), show_default=True)
def plot_paper_command(input_path: Path, output_dir: Path) -> None:
    written = plot_paper_table(input_path, output_dir)
    for path in written:
        click.echo(path)


if __name__ == "__main__":
    main()
