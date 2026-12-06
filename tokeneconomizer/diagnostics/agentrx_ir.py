"""AgentRx Trajectory IR validator, vendored without any provider or evaluator.

Source: microsoft/AgentRx 7a18c79708e7671be15124460f4f7296107c2a55,
agentrx/ir/trajectory_ir.py (validate_ir).

MIT License

Copyright (c) Microsoft Corporation.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE

"""


def validate_ir(ir: dict) -> None:
    """
    Minimal validation for the IR shape described above.

    Convention in this implementation:
      - step.index is 1-based (must be >= 1)
      - substep.sub_index is 1-based (must be >= 1)
    """

    if not isinstance(ir, dict):
        raise ValueError("IR must be a dict")
    if "trajectory_id" not in ir or "steps" not in ir:
        raise ValueError("IR must have trajectory_id and steps")
    if not isinstance(ir["steps"], list):
        raise ValueError("IR.steps must be a list")
    if "trajectory_id" not in ir or "instruction" not in ir or "steps" not in ir:
        raise ValueError("IR must have trajectory_id, instruction, and steps")
    if not isinstance(ir["instruction"], str):
        raise ValueError("IR.instruction must be str")
    for s in ir["steps"]:
        if not isinstance(s, dict):
            raise ValueError("Each step must be a dict")
        if "index" not in s:
            raise ValueError("Step missing key: index")
        if not isinstance(s["index"], int):
            raise ValueError("Step.index must be int")
        if s["index"] < 0:
            raise ValueError("Step.index must be >= 0 (domain may be 0-based or 1-based)")

        subs = s.get("substeps", [])
        if not isinstance(subs, list):
            raise ValueError("Step.substeps must be list")

        for sub in subs:
            if not isinstance(sub, dict):
                raise ValueError("Each substep must be a dict")
            if "substeps" in sub:
                raise ValueError("Substeps cannot contain substeps (no recursion)")
            for k in ("sub_index", "role", "content"):
                if k not in sub:
                    raise ValueError(f"Substep missing key: {k}")
            if not isinstance(sub["sub_index"], int):
                raise ValueError("Substep.sub_index must be int")
            if sub["sub_index"] < 1:
                raise ValueError("Substep.sub_index must start at 1")
            if not isinstance(sub["role"], str) or not isinstance(sub["content"], str):
                raise ValueError("Substep.role/content must be str")
