from cyclopts import App

from drifttts.deploy import deploy
from drifttts.inference import inference
from drifttts.train import resume, train


def main():
    app = App("drifttts")

    @app.default()
    def _() -> None:
        """CLI Tools for [One-stage Single Step Text-to-Speech via Generative Drifting](https://arxiv.org/abs/2610.22960)"""
        app.help_print()

    app.command(train)
    app.command(resume)
    app.command(deploy)
    app.command(inference)
    app()
