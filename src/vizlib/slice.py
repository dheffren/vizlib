import polars as pl, re
#basic compiler for proof of concept. 
def compile_slice(expr: str, schema: list[str]) -> pl.Expr:
    if not expr.strip():
        return pl.lit(True)
    e = expr
    # translate "in {a,b}" → .is_in([a,b])
    e = re.sub(r'\bin\s*\{([^}]*)\}', lambda m: f".is_in([{m.group(1)}])", e)
    # replace column tokens with pl.col("...")
    for col in sorted(schema, key=len, reverse=True):
        e = re.sub(rf'(?<![\w"])({re.escape(col)})(?![\w"])', f'pl.col("{col}")', e)
    # boolean ops spacing
    e = e.replace("&", " & ").replace("|", " | ")
    return eval(e, {"pl": pl})