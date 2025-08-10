import typer

from .cli import (
    fit_gml,
    fit_tab,
    evaluate_gml,
    preprocess,
    construct_graph,
    list_builtin,
    download,
    get_node_embed
)

app = typer.Typer()

app.command()(fit_gml)
app.command()(fit_tab)
app.command()(evaluate_gml)
app.command()(preprocess)
app.command()(construct_graph)
app.command()(list_builtin)
app.command()(download)
app.command()(get_node_embed)

if __name__ == '__main__':
    app()
