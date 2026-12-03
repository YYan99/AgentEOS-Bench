"""LLM4AD function representation and source transformations."""

from __future__ import annotations

import ast
import copy
import dataclasses
import io
import tokenize
from collections.abc import Iterator, MutableSet
from typing import Any, Callable, List, Sequence, Tuple


# This file is part of the LLM4AD project (https://github.com/Optima-CityU/llm4ad).
# Last Revision: 2025/2/16
#
# ------------------------------- Copyright --------------------------------
# Copyright (c) 2025 Optima Group.
#
# Permission is granted to use the LLM4AD platform for research purposes.
# All publications, software, or other works that utilize this platform
# or any part of its codebase must acknowledge the use of "LLM4AD" and
# cite the following reference:
#
# Fei Liu, Rui Zhang, Zhuoliang Xie, Rui Sun, Kai Li, Xi Lin, Zhenkun Wang,
# Zhichao Lu, and Qingfu Zhang, "LLM4AD: A Platform for Algorithm Design
# with Large Language Model," arXiv preprint arXiv:2412.17287 (2024).
#
# For inquiries regarding commercial use or licensing, please contact
# http://www.llm4ad.com/contact.html
# --------------------------------------------------------------------------


@dataclasses.dataclass
class Function:
    """A parsed Python function."""

    name: str
    args: str
    body: str
    return_type: str | None = None
    docstring: str | None = None
    score: Any | None = None
    evaluate_time: float | None = None
    sample_time: float | None = None
    operator: str | None = 'Unknown'
    algorithm: str = ''

    def __str__(self) -> str:
        return_type = f' -> {self.return_type}' if self.return_type else ''

        function = f'def {self.name}({self.args}){return_type}:\n'
        if self.docstring:
            # self.docstring is already indented on every line except the first one.
            # Here, we assume the indentation is always four spaces.
            new_line = '\n' if self.body else ''
            function += f'    """{self.docstring}"""{new_line}'
        # self.body is already indented.
        function += self.body + '\n\n'
        return function

    def __setattr__(self, name: str, value: str) -> None:
        # Ensure there aren't leading & trailing new lines in `body`.
        if name == 'body':
            value = value.strip('\n')
        # Ensure there aren't leading & trailing quotes in `docstring``.
        if name == 'docstring' and value is not None:
            if '"""' in value:
                value = value.strip()
                value = value.replace('"""', '')
        super().__setattr__(name, value)

    def __eq__(self, other: Function):
        assert isinstance(other, Function)
        return (self.name == other.name and
                self.args == other.args and
                self.return_type == other.return_type and
                self.body == other.body)

    def to_code_without_docstring(self) -> str:
        """Return the function as a string without the docstring."""
        return_type = f' -> {self.return_type}' if self.return_type else ''
        function = f'def {self.name}({self.args}){return_type}:\n'
        function += self.body + '\n\n'
        return function

@dataclasses.dataclass(frozen=True)
class Program:
    """A parsed Python program."""

    # `preface` is everything from the beginning of the code till the first
    # function is found.
    preface: str
    functions: list[Function]

    def __str__(self) -> str:
        program = f'{self.preface}\n' if self.preface else ''
        program += '\n'.join([str(f) for f in self.functions])
        return program

    def find_function_index(self, function_name: str) -> int:
        """Returns the index of input function name."""
        function_names = [f.name for f in self.functions]
        count = function_names.count(function_name)
        if count == 0:
            raise ValueError(
                f'function {function_name} does not exist in program:\n{str(self)}'
            )
        if count > 1:
            raise ValueError(
                f'function {function_name} exists more than once in program:\n'
                f'{str(self)}'
            )
        index = function_names.index(function_name)
        return index

    def get_function(self, function_name: str) -> Function:
        index = self.find_function_index(function_name)
        return self.functions[index]

    def exec(self) -> List[Callable]:
        function_names = [f.name for f in self.functions]
        g = {}
        exec(str(self), g)
        callable_funcs = [g[name] for name in function_names]
        return callable_funcs

class _ProgramVisitor(ast.NodeVisitor):
    """Parses code to collect all required information to produce a `Program`.
    Note that we do not store function decorators.
    """

    def __init__(self, sourcecode: str):
        self._codelines: list[str] = sourcecode.splitlines()
        self._preface: str = ''
        self._functions: list[Function] = []
        self._current_function: str | None = None

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        """Collects all information about the function being parsed.
        """
        # We only care about first level functions.
        if node.col_offset == 0:
            self._current_function = node.name
            # --------------------------------------------------------------------------------------------
            # RZ: Here is an issue: some cases were not taken into consideration.
            # For instance, if the first parsed function has decorators,
            # these decorators will also be retained in the preceding code snippet.
            # However, in the algorithm's flow, these decorators are invalid,
            # leading to subsequent evaluations reporting errors.
            # --------------------------------------------------------------------------------------------
            # if not self._functions:
            #     self._preface = '\n'.join(self._codelines[:node.lineno - 1])
            # --------------------------------------------------------------------------------------------
            # Fix bugs: if the first function is decorated, find the smallest line_no of the decorator,
            # FIX bugs: and retrain the code above it as 'preface'.
            # --------------------------------------------------------------------------------------------
            if not self._functions:
                has_decorators = bool(node.decorator_list)
                if has_decorators:
                    # find the minimum line number and retain the code above
                    decorator_start_line = min(decorator.lineno for decorator in node.decorator_list)
                    self._preface = '\n'.join(self._codelines[:decorator_start_line - 1])
                else:
                    self._preface = '\n'.join(self._codelines[:node.lineno - 1])
            # --------------------------------------------------------------------------------------------
            function_end_line = node.end_lineno
            body_start_line = node.body[0].lineno - 1
            # Extract the docstring.
            docstring = None
            if (isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)):
                docstring = f'    """{ast.literal_eval(ast.unparse(node.body[0]))}"""'
                if len(node.body) > 1:
                    # ----------------------------------------------------------------------------
                    # RZ: If the next line of the docstring is also comment that starts with "#"
                    # We should preserve it.
                    # ----------------------------------------------------------------------------
                    # body_start_line = node.body[1].lineno - 1
                    # ----------------------------------------------------------------------------
                    # Fix bugs: If we find the docstring, the function body start with
                    # Fix bugs: body[0].end_lineno, where body[0] refers to the docstring node.
                    # ----------------------------------------------------------------------------
                    body_start_line = node.body[0].end_lineno
                    # ----------------------------------------------------------------------------
                else:
                    body_start_line = function_end_line

            self._functions.append(Function(
                name=node.name,
                args=ast.unparse(node.args),
                return_type=ast.unparse(node.returns) if node.returns else None,
                docstring=docstring,
                body='\n'.join(self._codelines[body_start_line:function_end_line]),
            ))
        self.generic_visit(node)

    def return_program(self) -> Program:
        return Program(preface=self._preface, functions=self._functions)

class TextFunctionProgramConverter:
    """Convert text to Program instance and Function instance,
    Convert Program instance to Function instance, and Function instance to Program instance.
    """

    @classmethod
    def text_to_program(cls, program_str: str) -> Program | None:
        """Returns Program object by parsing input text using Python AST.
        """
        try:
            # We assume that the program is composed of some preface (e.g. imports,
            # classes, assignments, ...) followed by a sequence of functions.
            tree = ast.parse(program_str)
        except (SyntaxError, TypeError, ValueError, RecursionError):
            return None
        visitor = _ProgramVisitor(program_str)
        visitor.visit(tree)
        return visitor.return_program()

    @classmethod
    def text_to_function(cls, program_str: str) -> Function | None:
        """Returns Function object by parsing input text using Python AST.
        """
        program = cls.text_to_program(program_str)
        if program is None:
            return None
        if len(program.functions) != 1:
            raise ValueError(f'Only one function expected, got {len(program.functions)}'
                             f':\n{program.functions}')
        return program.functions[0]

    @classmethod
    def function_to_program(cls, function: str | Function, template_program: str | Program) -> Program | None:
        """Replace the template body, returning None for unparseable text."""
        if isinstance(function, str):
            function = cls.text_to_function(function)
        else:
            function = copy.deepcopy(function)
        if function is None:
            return None

        if isinstance(template_program, str):
            template_program = cls.text_to_program(template_program)
        else:
            template_program = copy.deepcopy(template_program)
        if template_program is None:
            return None

        if len(template_program.functions) != 1:
            raise ValueError(f'Only one function expected, got {len(template_program.functions)}'
                             f':\n{template_program.functions}')
        template_program.functions[0].body = function.body
        return template_program

    @classmethod
    def program_to_function(cls, program: str | Program) -> Function | None:
        """Extract one function, returning None for unparseable text."""
        if isinstance(program, str):
            program = cls.text_to_program(program)
        else:
            program = copy.deepcopy(program)
        if program is None:
            return None
        if len(program.functions) != 1:
            raise ValueError(f'Only one function expected, got {len(program.functions)}'
                             f':\n{program.functions}')
        return program.functions[0]

class ModifyCode:
    @classmethod
    def add_decorator(
            cls,
            program: str,
            function_name: str,
            decorator_name: str | List[str],
            decorator_args: List[str | Tuple[str, Any]] = None) -> str:
        """Add wrapper: @module_name.wrapper_name(...) to the function.
        Args:
            program       : The program in string.
            function_name : The name of the function that to be decorated.
            decorator_name: The name of the decorator. This argument can be list of str(s) or a str splited by '.'.
                            Example: ['numba', 'jit'], 'numba.jit', ['a', 'b', 'c'], 'a.b.c'.
            decorator_args: The args and kwargs of the decorator.

        Example 1:
        ----------------------------------------------------------------------------------
        >>> program = '''
        ... def f():
        ...     return 0'''
        >>> ModifyCode.add_decorator(program, 'f', 'torch.jit.script')
        '@torch.jit.script()\\ndef f():\\n    return 0'
        >>>
        ----------------------------------------------------------------------------------

        Example 2:
        ----------------------------------------------------------------------------------
        >>> program = '''
        ... def f():
        ...     return 0'''
        >>> ModifyCode.add_decorator(program, 'f', ['numba', 'jit'], [('nopython', True)])
        '@numba.jit(nopython=True)\\ndef f():\\n    return 0'
        >>>
        ----------------------------------------------------------------------------------

        Example 3:
        ----------------------------------------------------------------------------------
        >>> program = '''
        ... def f():
        ...     return 0'''
        >>> ModifyCode.add_decorator(program, 'f', 'a.b.c.d', [1, True, ('e', 'all'), ('f', True)])
        "@a.b.c.d(1, True, e='all', f=True)\\ndef f():\\n    return 0"
        >>>
        ----------------------------------------------------------------------------------
        """
        return _add_decorator(
            program, function_name, decorator_name, decorator_args
        )

    @classmethod
    def add_import_package_statement(
            cls,
            program: str,
            package_name: str,
            as_name: str | None = None,
            *,
            check_imported: bool = True
    ) -> str:
        """Add 'import package_name as as_name' in the program code.
        Args:
            program       : The program in string.
            package_name  : The name of the package to be imported.
            as_name       : The alias of the imported package. Such as 'np' to 'numpy'.
            check_imported: Check if 'import {package_name} as {as_name}' statement has already existed,
                            this function returns the original program if it exists.
        """
        tree = ast.parse(program)
        if check_imported:
            # check if 'import package_name' code exists
            package_imported = False
            for node in tree.body:
                if isinstance(node, ast.Import) and any(alias.name == package_name for alias in node.names):
                    package_imported = True
                    break

            if package_imported:
                return ast.unparse(tree)

        # add 'import package_name' to the top of the program
        import_node = ast.Import(names=[ast.alias(name=package_name, asname=as_name)])
        tree.body.insert(0, import_node)
        program = ast.unparse(tree)
        return program

    @classmethod
    def add_numpy_random_seed_to_func(cls, program: str, func_name: str, seed: int = 2024) -> str:
        tree = ast.parse(program)

        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == func_name:
                node.body = [ast.parse(f'np.random.seed({seed})').body[0]] + node.body

        modified_code = ast.unparse(tree)
        return modified_code

    @classmethod
    def replace_div_with_protected_div(
            cls,
            program: str,
            delta: float = 1e-5,
            numba_accelerate: bool = False,
            return_div_func_name: bool = False
    ) -> str | Tuple[str, str]:
        protected_div_str = f'''
def _protected_div(x, y, delta={delta}):
    return x / (y + delta)
        '''
        tree = ast.parse(program)
        transformer = _CustomDivisionTransformer('_protected_div')
        modified_tree = transformer.visit(tree)
        modified_code = ast.unparse(modified_tree)
        modified_code = '\n'.join([modified_code, '', protected_div_str])
        if numba_accelerate:
            modified_code = cls.add_numba_decorator(modified_code, '_protected_div')

        if return_div_func_name:
            return modified_code, '_protected_div'
        return modified_code

    @classmethod
    def add_np_random_seed_below_numpy_import(cls, program: str, seed: int = 2024) -> str:
        """Add 'import numpy as np' statement (if needed) to the program and insert 'np.random.seed(seed)' under it.
        Args:
            program: program you want to add.
            seed   : seed number.
        Returns:
            modified_code: program with 'np.random.seed(...)'.
        """
        program = cls.add_import_package_statement(program, 'numpy', 'np')
        tree = ast.parse(program)

        # find 'import numpy as np'
        found_numpy_import = False

        # find 'import numpy as np' statement
        for node in tree.body:
            if isinstance(node, ast.Import) and any(alias.name == 'numpy' and alias.asname == 'np' for alias in node.names):
                found_numpy_import = True
                # insert new node
                node_idx = tree.body.index(node)
                seed_node = ast.Expr(
                    value=ast.Call(
                        func=ast.Attribute(
                            value=ast.Attribute(
                                value=ast.Name(id='np', ctx=ast.Load()),
                                attr='random',
                                ctx=ast.Load()
                            ),
                            attr='seed',
                            ctx=ast.Load()
                        ),
                        args=[ast.Constant(value=seed)],
                        keywords=[]
                    )
                )
                tree.body.insert(node_idx + 1, seed_node)

        if not found_numpy_import:
            raise ValueError("No 'import numpy as np' found in the code.")

        modified_code = ast.unparse(tree)
        return modified_code

    @classmethod
    def add_numba_decorator(cls, program: str, function_name: str | List[str]) -> str:
        """
        This function aims to accelerate the evaluation of the searched code. This is achieved by decorating '@numba.jit()'
        to the function_to_evolve or other functions in the specification that can be speed up using numba.
        However, it should be noted that not all numpy functions support numba acceleration: such as np.piecewise().
        So use this function wisely. Haha!

        Example input program:
        ----------------------------------------------------------
            def func(a: np.ndarray):
                return a * 2
        ----------------------------------------------------------
        Example output program:
        ----------------------------------------------------------
            import numba

            numba.jit()
            def func(a: np.ndarray):
                return a * 2
        ----------------------------------------------------------
        """
        if isinstance(function_name, str):
            return _add_numba_decorator(program, function_name)
        for f_name in function_name:
            program = _add_numba_decorator(program, f_name)
        return program

    @classmethod
    def rename_function(cls, code: str, source_name: str, target_name: str) -> str:
        """Renames function calls from `source_name` to `target_name`.
        """
        if source_name not in code:
            return code
        modified_tokens = []
        for token, is_call in _yield_token_and_is_call(code):
            if is_call and token.string == source_name:
                # Replace the function name token
                modified_token = tokenize.TokenInfo(
                    type=token.type,
                    string=target_name,
                    start=token.start,
                    end=token.end,
                    line=token.line
                )
                modified_tokens.append(modified_token)
            else:
                modified_tokens.append(token)
        return _untokenize(modified_tokens)

    @classmethod
    def get_functions_name(cls, code: str) -> MutableSet[str]:
        """Returns the set of all function name in `code`.
        """
        return set(token.string for token, is_call in
                   _yield_token_and_is_call(code) if is_call)

    @classmethod
    def yield_decorated(cls, code: str, module: str, name: str) -> Iterator[str]:
        """Yields names of functions decorated with `@module.name` in `code`.
        """
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                for decorator in node.decorator_list:
                    attribute = None
                    if isinstance(decorator, ast.Attribute):
                        attribute = decorator
                    elif isinstance(decorator, ast.Call):
                        attribute = decorator.func
                    if (attribute is not None
                            and attribute.value.id == module
                            and attribute.attr == name):
                        yield node.name

def _tokenize(code: str) -> Iterator[tokenize.TokenInfo]:
    """Transforms `code` into Python tokens."""
    code_bytes = code.encode()
    code_io = io.BytesIO(code_bytes)
    return tokenize.tokenize(code_io.readline)

def _untokenize(tokens: Sequence[tokenize.TokenInfo]) -> str:
    """Transforms a list of Python tokens into code."""
    code_bytes = tokenize.untokenize(tokens)
    return code_bytes.decode()

def _yield_token_and_is_call(code: str) -> Iterator[tuple[tokenize.TokenInfo, bool]]:
    """Yields each token with a bool indicating whether it is a function call.
    """
    tokens = _tokenize(code)
    prev_token = None
    is_attribute_access = False
    for token in tokens:
        if (prev_token and  # If the previous token exists and
                prev_token.type == tokenize.NAME and  # it is a Python identifier
                token.type == tokenize.OP and  # and the current token is a delimiter
                token.string == '('):  # and in particular it is '('.
            yield prev_token, not is_attribute_access
            is_attribute_access = False
        else:
            if prev_token:
                is_attribute_access = (
                        prev_token.type == tokenize.OP and prev_token.string == '.'
                )
                yield prev_token, False
        prev_token = token
    if prev_token:
        yield prev_token, False


def _add_decorator(
        program: str,
        function_name: str,
        decorator_name: str | List[str],
        decorator_args: List[str | Tuple[str, Any]] = None) -> str:
    """Add wrapper: @a.b.c(xx=True) to the function.
    """
    args, kwargs = [], []
    if decorator_args is not None:
        for arg in decorator_args:
            if isinstance(arg, tuple):
                kwargs.append(ast.keyword(arg=arg[0], value=ast.Constant(value=arg[1])))
            else:
                args.append(ast.arg(arg=str(arg)))

    # construct decorator
    if isinstance(decorator_name, str):
        module_parts = decorator_name.split('.')
    else:
        module_parts = decorator_name
    attribute_node = ast.Name(id=module_parts[0], ctx=ast.Load())

    for part in module_parts[1:-1]:
        attribute_node = ast.Attribute(value=attribute_node, attr=part, ctx=ast.Load())

    decorator = ast.Call(
        func=ast.Attribute(value=attribute_node, attr=module_parts[-1], ctx=ast.Load()),
        args=args,
        keywords=kwargs,
    )

    # parse to syntax tree
    tree = ast.parse(program)

    # traverse the tree, and find the function_to_run
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == function_name:
            # add the decorator to the decorator_list of the node
            node.decorator_list.append(decorator)

    # turn the tree to string and return
    modified_program = ast.unparse(tree)
    return modified_program

def _add_numba_decorator(
        program: str,
        function_name: str
) -> str:
    # parse to syntax tree
    tree = ast.parse(program)

    # check if 'import numba' already exists
    numba_imported = False
    for node in tree.body:
        if isinstance(node, ast.Import) and any(alias.name == 'numba' for alias in node.names):
            numba_imported = True
            break

    # add 'import numba' to the top of the program
    if not numba_imported:
        import_node = ast.Import(names=[ast.alias(name='numba', asname=None)])
        tree.body.insert(0, import_node)

    # traverse the tree, and find the function_to_run
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == function_name:
            # the '@numba.jit()' decorator instance
            decorator = ast.Call(
                func=ast.Attribute(
                    value=ast.Name(id='numba', ctx=ast.Load()),
                    attr='jit',
                    ctx=ast.Load()
                ),
                args=[],  # args do not have argument name
                keywords=[ast.keyword(arg='nopython', value=ast.Constant(value=True))]
                # keywords have argument name
            )
            # add the decorator to the decorator_list of the node
            node.decorator_list.append(decorator)

    # turn the tree to string and return
    modified_program = ast.unparse(tree)
    return modified_program

class _CustomDivisionTransformer(ast.NodeTransformer):
    def __init__(self, custom_divide_func_name: str):
        super().__init__()
        self._custom_div_func = custom_divide_func_name

    def visit_BinOp(self, node):
        self.generic_visit(node)  # recur visit child nodes
        if isinstance(node.op, ast.Div):
            # self-defined node
            custom_divide_call = ast.Call(
                func=ast.Name(id=self._custom_div_func, ctx=ast.Load()),
                args=[node.left, node.right],
                keywords=[]
            )
            return custom_divide_call
        return node
