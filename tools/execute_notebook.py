"""Execute the analysis notebook using the interpreter that invoked this script."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import sys

import nbformat


def execute_in_process(book):
    """Use IPython display formatting without a kernel transport."""
    from base64 import b64encode
    from io import BytesIO

    from IPython.core.interactiveshell import InteractiveShell
    from traitlets.config import Config
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config=Config()
    config.HistoryManager.enabled=False
    shell=InteractiveShell.instance(config=config)
    scope=shell.user_ns
    sys.path.insert(0,str(Path.cwd()))
    number=0
    for cell in book.cells:
        if cell.cell_type!="code":
            continue
        number+=1
        outputs=[]
        stream=StringIO()

        def flush():
            value=stream.getvalue()
            if value:
                outputs.append(nbformat.v4.new_output("stream",name="stdout",text=value))
                stream.seek(0)
                stream.truncate(0)

        def publish(data, metadata=None, **kwargs):
            flush()
            outputs.append(nbformat.v4.new_output("display_data",data=data,metadata=metadata or {}))

        def show():
            for fignum in plt.get_fignums():
                png=BytesIO()
                plt.figure(fignum).savefig(png,format="png",dpi=120,bbox_inches="tight")
                publish({"image/png":b64encode(png.getvalue()).decode("ascii")})
            plt.close("all")

        shell.display_pub.publish=publish
        plt.show=show
        with redirect_stdout(stream), redirect_stderr(stream):
            # The release notebook uses ordinary Python code cells.
            exec(compile(cell.source,f"<notebook cell {number}>","exec"),scope)
        flush()
        cell.outputs=outputs
        cell.execution_count=number
    book.metadata["execution_backend"]="IPython in-process, Matplotlib Agg"
    return book


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input", type=Path, default=Path("Arithmetic_Reasoning.ipynb"))
    parser.add_argument("--in-process",action="store_true",help="Execute Python cells without Jupyter kernel sockets")
    parser.add_argument("--timeout", type=int, default=900, help="Jupyter timeout in seconds per cell")
    args=parser.parse_args()
    book=nbformat.read(args.input, as_version=4)
    if args.in_process:
        completed=execute_in_process(book)
    else:
        from jupyter_client import KernelManager
        from nbclient import NotebookClient
        km=KernelManager(kernel_name="python3")
        km.kernel_spec.argv[0]=sys.executable
        completed=NotebookClient(book, km=km, timeout=args.timeout, resources={"metadata":{"path":str(Path.cwd())}}).execute()
    nbformat.validate(completed)
    nbformat.write(completed, args.output)
    print(f"Executed {sum(c.cell_type=='code' for c in completed.cells)} code cells: {args.output}")


if __name__=="__main__":
    main()
