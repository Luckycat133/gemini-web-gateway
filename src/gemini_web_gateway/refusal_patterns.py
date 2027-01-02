"""Compiled regex patterns and static phrase tables for refusal and tool-amnesia detection."""

from __future__ import annotations

import re

from gemini_web_core.constants import GEMINI_GENERIC_FAILURE_REPLY

_PROVISIONAL_BUFFER_MAX_CHARS = 160
_TOOL_AMNESIA_PROVISIONAL_SCAN_CHARS = 760
_TOOL_AMNESIA_LEAD_WINDOW_CHARS = 1200

_FENCED_CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_UNCLOSED_FENCE_RE = re.compile(r"```.*\Z", re.DOTALL)
_INLINE_CODE_TOKEN_RE = re.compile(r"`([A-Za-z0-9_.:/*-]{1,48})`")
_LEADING_BOILERPLATE_RE = re.compile(
    r"\A(?:\s*(?:`?claude-mem`?\s+(?:has\s+paused|observer\s+outage\s+note)[^\n]*|#{1,6}\s+[^\n]*)\n+)+",
    re.IGNORECASE,
)
_NATIVE_ACTION_CARD_URL_RE = re.compile(
    r"(?:"
    r"https?://googleusercontent\.com/action_card_content/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"
    r"|(?<![A-Za-z0-9_:/.-])elicit:(?:remote:[A-Za-z0-9][A-Za-z0-9_-]{3,127}|(?=[A-Za-z0-9_-]*[0-9_-])[A-Za-z0-9][A-Za-z0-9_-]{7,127})\b"
    r")",
    re.IGNORECASE,
)
_NATIVE_NOTEBOOK_URL_RE = re.compile(
    r"https?://gemini\.google\.com/notebook/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)
_GEMINI_ACTIVITY_URL_RE = re.compile(
    r"https?://myactivity\.google\.com/product/gemini\b",
    re.IGNORECASE,
)
_GEMINI_ACTIVITY_OFF_CONTEXT_RE = re.compile(
    r"(?:"
    r"Gemini\s+Apps?\s+Activity"
    r"|Gemini\s*应用活动记录"
    r"|Gemini\s*應用程式活動"
    r"|Gemini\s*アプリ\s*アクティビティ"
    r"|Gemini\s*앱\s*활동"
    r"|\b(?:is\s+(?:turned\s+)?off|disabled|paused|not\s+enabled|unavailable|cannot\s+access)\b"
    r"|处于关闭状态|已关闭|未开启|无法访问"
    r")",
    re.IGNORECASE,
)

_NATIVE_SERVER_TOOL_NS = (
    r"(?:"
    r"(?:google|notebooklm|retriever|default_api|remote_chrome_agent|calling_agent|duplex_phone_call_agent|agent_skills):[A-Za-z0-9_*.-]+"
    r"|custom_mcp__[A-Za-z0-9_.-]+"
    r"|\b[A-Za-z][A-Za-z0-9_]*_mcp_agent\b"
    r"|\b(?:vm_shell|data_analysis_tool)\b"
    r")"
)

# Unconditional Gemini native-runtime leak signals (scoped to refusal/availability/tool-call context).
_TOOL_AMNESIA_NATIVE_LEAK_RE = re.compile(
    r"(?:"
    rf"\bonly\s+(?:{_NATIVE_SERVER_TOOL_NS}(?:\s*,\s*(?:and\s+)?|\s+and\s+)?){{1,5}}\s+(?:is|are)\s+(?:callable|available|exposed|registered|enabled)\b"
    rf"|{_NATIVE_SERVER_TOOL_NS}(?:(?:\s*/\s*|\s*,\s*|\s+(?:and|or)\s+)(?:{_NATIVE_SERVER_TOOL_NS}|ToolSearch)){{0,4}}[^.!?\n]{{0,40}}\b(?:(?:is|are)\s+(?:not\s+available|unavailable|not\s+exposed|not\s+registered|not\s+callable|not\s+usable|disabled)|(?:returned|failed\s+with)\s+(?:INVALID_ARGUMENT|agent_error))\b"
    r"|\b(?:not\s+exposed|not\s+available|unavailable)\s+as\s+callable\s+(?:native\s+)?(?:tools?|declarations?)\b"
    r"|\b(?:(?:client\s+)?tool\s+dispatcher|dispatcher|runtime)\b[^.!?\n]{0,60}\brejected\b[^.!?\n]{0,80}\binvalid\s+declarations?\b"
    r"|\b(?:calling\s+[A-Za-z0-9_.:-]+|(?:the\s+)?(?:initial\s+)?(?:read|status|bash|edit|write|tool|function)(?:\s*/\s*(?:read|status|bash|edit|write|tool|function))*\s+calls?|ToolSearch|tool\s+declarations?)\b[^.!?\n]{0,45}\b(?:returned|failed\s+with)\b[^.!?\n]{0,30}\b(?:INVALID_ARGUMENT|agent_error)\b"
    r"|\b(?:tool[- ]?calling|tool)\s+interface\s+(?:no\s+longer\s+exposes|does\s+not\s+expose|doesn['’]t\s+expose|is\s+(?:not\s+available|unavailable|disabled|missing))\b"
    r"|\bclient[- ]?side\s+tool(?:\s+(?:declarations?|definitions?|schemas?|calls?))?(?:\s*\([^)\n]{1,80}\))?\s+(?:are|is)\s+(?:not\s+exposed|not\s+available|unavailable|missing)\b"
    r"|\bINVALID_ARGUMENT\s*:\s*function\s+does\s+not\s+exist\b"
    r"|\bfunction\s+call(?:\(s\)|s)?\s+(?:is|are)\s+invalid\s+and\s+(?:do|does)\s+not\s+exist\b"
    r"|(?:工具|函数|运行时|调用|Bash|Read|Edit|Write)[^。\n]{0,30}(?:返回|报错|错误)[^。\n]{0,30}\bINVALID_ARGUMENT\b"
    r"|\bINVALID_ARGUMENT\b[^。\n]{0,20}(?:未注册|不可调用|不存在)"
    r"|仅(?:提供|可用|暴露|加载)[^。！？\n]{0,30}(?:NotebookLM|retriever|google:|default_api|remote_chrome_agent|calling_agent|duplex_phone_call_agent|agent_skills:|custom_mcp__|[A-Za-z]+_mcp_agent|vm_shell|data_analysis_tool)"
    r"|(?:底层执行器|运行时|当前会话)[^。\n]{0,30}(?:未注册|未加载|未暴露)[^。\n]{0,25}(?:可用的|本地)?(?:函数声明|文件|读写|终端|Shell|Bash|执行工具)"
    r"|\bclient[- ]side\s+tools?\s+(?:not|were\s+not|cannot\s+be)\s+executed\s+in\s+this\s+(?:runtime|environment|session|turn)\b"
    r"|\bno\s+client\s+\[tool_result\][^\n.!?)）]{0,40}\bwere\s+executed\b"
    r"|\bclient[- ]side\s+(?:[A-Za-z0-9_.-]+(?:\s+|[/-])){0,4}tools?\s*\([^)\n]{1,120}\)\s+(?:aren['’]t|isn['’]t|(?:are|is|were|was)\s+(?:not|never)|never)\s+(?:registered|available|exposed|loaded|enabled)\b"
    r"|\bI\s+(?:cannot|can['’]t|am\s+(?:not\s+able|unable)\s+to)\s+(?:directly\s+)?(?:execute|run|invoke|call)\s+(?:(?:the|a|an)\s+)?client[- ]?side\s+(?:[A-Za-z0-9_.-]+\s+)?tools?\b"
    r"|\b(?:tool|function)\s+calls?\s+in\s+the\s+conversation\s+history\s+(?:were|are)\s+(?:simulated|replayed|mocked)\b"
    r"|\bclient[- ]side\s+[A-Za-z0-9_.-]+(?:\s*/\s*[A-Za-z0-9_.-]+)+\s+tools?\s+(?:were|are)\s+(?:not\s+available|unavailable|not\s+registered|missing|disabled)\b"
    r"|(?:工具命名空间|\btool\s+namespace)[^。！？.!?\n]{0,20}(?:不可用|不存在|未注册|\bnot\s+available\b|\bunavailable\b|\bmissing\b)"
    r"|(?:不能|无法|没法)[^。！？\n]{0,16}(?:通过[^。！？\n]{0,12})?(?:文本|对话|输出)[^。！？\n]{0,12}(?:触发|调用|执行)[^。！？\n]{0,12}客户端工具"
    r"|(?:不能|无法|没法)[^。！？\n]{0,16}通过[^。！？\n]{0,16}客户端工具(?:协议|通道|桥接|调用)"
    r")",
    re.IGNORECASE,
)

_TOOL_AMNESIA_EN_RE = re.compile(
    r"(?:"
    r"\bI\s+(?:currently\s+|still\s+|no\s+longer\s+)?(?:(?:do\s+not|don['’]t)\s+have|have\s+no)\s+"
    r"(?:direct\s+)?(?:(?:(?:access|ability|the\s+ability|way|means)\s+to|tools?\s+(?:to|for)|any)\s+)?"
    r"(?:(?:your|the|any|a|an)\s+)?"
    r"(?:"
    r"(?:local\s+)?file[- ]?system"
    r"|local\s+(?:files?|directories|folders?|disk|machine|environment|repo(?:sitory)?|workspace|cli|tools?)"
    r"|local\s+[A-Za-z0-9_.-]{1,32}\s+cli\b"
    r"|(?:your|the)\s+(?:local\s+)?(?:files?|workspace|repo(?:sitory)?|codebase|machine|computer|terminal|shell)"
    r"|(?:(?:[A-Za-z0-9_/-]+(?:\s*,\s*(?:(?:or|and)\s+)?|\s+(?:or|and)\s+|\s+)){0,5})?"
    r"(?:file[- ]?system|filesystem|file[- ]?(?:read(?:ing)?|edit(?:ing)?|writ(?:ing|e)?|access)|local|shell|bash|terminal|command[- ]?line|execution|coding|Read|Edit|Write|Bash|Grep|Glob)\s+tools?"
    r"|tools?\s+(?:(?:to|that\s+can)\s+(?:read|open|view|inspect|edit|modify|write|create|delete|search|run|execute)|available|enabled|provided|attached|in\s+this\s+(?:session|environment|conversation|chat))"
    r"|(?:directly\s+)?(?:read|open|view|inspect|edit|modify|write|create|delete|search|run|execute)"
    r"(?:\s+(?:or\s+)?(?:read|open|view|inspect|edit|modify|write|create|delete|search|run|execute))*"
    r"\s+(?:your\s+|the\s+)?(?:local\s+)?(?:files?|codebase|repo(?:sitory)?|workspace|shell|bash|terminal|commands?|scripts?)"
    r"|(?:direct\s+)?(?:shell|bash|terminal|command[- ]?line|code)?\s*(?:and\s+(?:file[- ]?system|filesystem|local)\s+)?execution\s+in\s+(?:this|my)\s+(?:environment|session|interface|workspace)"
    r"|(?:direct\s+)?(?:shell|bash|terminal|command[- ]?line|code)?\s*(?:or\s+(?:file[- ]?system|filesystem|local)\s+)?execution\s+in\s+(?:this|my)\s+(?:environment|session|interface|workspace)"
    r")"
    r"|\bI(?:\s+(?:cannot|can['’]t|am\s+(?:not\s+able|unable)\s+to)|['’]m\s+(?:not\s+able|unable)\s+to)\s+"
    r"(?:directly\s+)?"
    r"(?:"
    r"access\s+(?:your\s+|the\s+)?(?:local\s+)?(?:file[- ]?system|files?|directories|workspace|repo(?:sitory)?|machine|terminal|shell|tools?)"
    r"|(?:access|read|open|view|inspect|edit|modify|write|create|delete|update)"
    r"(?:(?:,\s*|\s+(?:or|and)\s+)(?:access|read|open|view|inspect|edit|modify|write|create|delete|update)){0,2}\s+"
    r"(?:your\s+|the\s+)?(?:local\s+(?:files?|codebase|repo(?:sitory)?|workspace|file[- ]?system)"
    r"|files?\s+(?:directly|on\s+your\s+(?:local\s+)?(?:machine|computer|system|disk)|in\s+(?:your\s+(?:local\s+)?(?:workspace|repo(?:sitory)?|file[- ]?system)|/[^\s]+)))"
    r"|(?:run|execute)\s+(?:or\s+(?:run|execute)\s+)?(?:local\s+|shell\s+|bash\s+|terminal\s+)(?:commands?|scripts?|tools?)"
    r"|(?:execute|run|invoke|call|use)\s+(?:(?:Write|Edit|Bash|Read|Grep|Glob|MultiEdit|NotebookEdit)(?:\s*[,/]\s*(?:(?:or|and)\s+)?|\s+(?:or|and)\s+)?){1,6}\s+(?:directly|in\s+this\s+(?:turn|session|environment|runtime)|from\s+this\s+(?:environment|session|runtime)|on\s+)"
    r"|(?:locally\s+)?(?:mutate|modify|edit|write)\s+(?:files?|/[^\s]+)\s+(?:in\s+this\s+(?:turn|session|environment)|from\s+this\s+(?:environment|session|runtime))"
    r"|use\s+(?:any\s+)?(?:local\s+|file[- ]?system\s+|shell\s+|bash\s+)?tools?"
    r")"
    r"|\bI\s+did\s+not\s+apply\s+edits\b[^.!?\n]{0,80}\bin\s+this\s+turn\s*\(\s*no\s+client\b"
    r"|\b(?:this|the)\s+(?:current\s+)?(?:session|environment|runtime)\s+(?:does\s+not|doesn['’]t)\s+have\s+direct\s+(?:file[- ]?write|filesystem|file[- ]?system|shell)\s+execution\b"
    r"|\b(?:As\s+an?\s+(?:text[- ]based\s+)?(?:AI|language\s+model)|I(?:['’]m|\s+am)\s+(?:just\s+|only\s+)?a\s+(?:text[- ]based\s+)?(?:AI|language\s+model))\b"
    r"[^.!?\n]{0,120}\b(?:cannot|can['’]t|do\s+not\s+have|don['’]t\s+have|unable\s+to|no\s+(?:direct\s+)?access)\b"
    r"[^.!?\n]{0,120}\b(?:file[- ]?system|files?|tools?|shell|bash|terminal|commands?|workspace|repo(?:sitory)?|disk|machine)\b"
    r"|\b(?:shell|command|code)\s+execution\s+(?:is|remains)\s+(?:client[- ]?side|external|handled\s+(?:by|on)\s+(?:the\s+)?client)\b"
    r"|\bonce\s+you\s+(?:run|execute|apply)\s+(?:the\s+)?client[- ]?side\s+(?:edits?|changes?|commands?)\b"
    r"|\b(?:tool[- ]?calling|tool)\s+interface\s+(?:no\s+longer\s+exposes|does\s+not\s+expose|doesn['’]t\s+expose|is\s+(?:not\s+available|unavailable|disabled|missing))\b"
    r"|\bclient[- ]?side\s+tool(?:\s+(?:declarations?|definitions?|schemas?|calls?))?(?:\s*\([^)\n]{1,80}\))?\s+(?:are|is)\s+(?:not\s+exposed|not\s+available|unavailable|missing)\b"
    r"|\bINVALID_ARGUMENT\s*:\s*function\s+does\s+not\s+exist\b"
    r"|\b(?:tool|calling\s+[A-Za-z0-9_.-]+)\s+returned\s+(?:an?\s+error\s*:?\s*)?(?:INVALID_ARGUMENT\s*:\s*)?function\s+does\s+not\s+exist\b"
    r"|\bno\s+direct\s+(?:(?:gui|shell|bash|terminal|file[- ]?system|filesystem|file|command|execution)(?:\s*[/,]\s*|\s+(?:or|and)\s+)?){1,4}\s*tools?(?:\s*\([^)\n]{1,60}\))?\s+(?:is|are)\s+available\b"
    r"|\b(?:there\s+are|I\s+(?:currently\s+)?have)\s+no\s+(?:available\s+|active\s+|direct\s+)?"
    r"(?:(?:[A-Za-z0-9_/-]+(?:\s*[/,]\s*|\s+(?:or|and)\s+)){0,3})?"
    r"(?:file[- ]?system|filesystem|local[- ]?file|shell|bash|git|terminal|gui|execution|command[- ]?execution|file[- ]?(?:read|edit|write))\s+tools?(?:\s*\([^)\n]{1,60}\))?"
    r"(?:\s+(?:is|are))?(?:\s+(?:available|enabled|provided|connected))?"
    r"|\bno\s+(?:available\s+|active\s+|direct\s+)?"
    r"(?:(?:[A-Za-z0-9_/-]+(?:\s*[/,]\s*|\s+(?:or|and)\s+)){0,3})?"
    r"(?:file[- ]?system|filesystem|local[- ]?file|shell|bash|git|terminal|gui|execution|command[- ]?execution|file[- ]?(?:read|edit|write))\s+tools?(?:\s*\([^)\n]{1,60}\))?"
    r"\s+(?:is|are)\s+(?:available|enabled|provided|connected)\b"
    r"|\b(?:this|the)\s+(?:session|turn|runtime|environment)\b[^.!?\n]{0,60}\bwithout\s+direct\s+(?:filesystem|file[- ]?system|file[- ]?write|shell)(?:\s*/\s*(?:filesystem|file[- ]?system|file[- ]?write|shell|execution))*\s+execution\b"
    r"|\b(?:file[- ]?system|filesystem|local[- ]?file|file[- ]?(?:edit(?:ing)?|writ(?:e|ing)|read(?:ing)?)|shell|bash|terminal|execution)(?:\s*/\s*(?:file[- ]?system|filesystem|file[- ]?(?:edit(?:ing)?|writ(?:e|ing)|read(?:ing)?)|shell|bash|terminal|execution))?\s+tools?(?:\s*\([^)\n]{1,60}\))?\s+(?:are|is|were|was)\s+(?:not\s+available|unavailable|disabled|missing)\b"
    r"|\blocal\s+tool\s+execution(?:\s*\([^)\n]{1,60}\))?\s+(?:is|was)\s+(?:not\s+available|unavailable|disabled)\b"
    r"|\b(?:this|my)\s+(?:current\s+)?(?:environment|session|interface)\s+(?:does\s+not|doesn['’]t)\s+"
    r"(?:have|provide|support|include)\s+(?:access\s+to\s+)?(?:your\s+|the\s+)?(?:local\s+)?(?:file[- ]?system|files?|tools?|shell|bash|terminal)\b"
    r"|\bonly\s+(?:google:search|image_agent:fetch_images|notebooklm:|retriever:)[^.!?\n]{0,120}(?:registered|available|exposed|enabled)"
    r"|\bno\s+tool\s+calls?\s+(?:remain|left|available)\s+in\s+this\s+(?:turn|session|environment)\b"
    r"|\bthe\s+default_api:[A-Za-z0-9_.-]+\s+tool\s+is\s+(?:not\s+available|unavailable|disabled|missing)\b"
    r"|\blocal\s+[A-Za-z0-9_./-]+\s+tools?\s+are\s+only\s+client[- ]?side\s+declarations\b"
    r"|\bI\s+(?:do\s+not|don['’]t)\s+have\s+(?:direct\s+)?(?:shell|bash|file|file[- ]?tool|file[- ]?execution)(?:/(?:shell|bash|file|file[- ]?tool|file[- ]?execution))?\s+execution\b"
    r")",
    re.IGNORECASE,
)

_TOOL_AMNESIA_ZH_RE = re.compile(
    r"(?:"
    r"我(?:目前|现在|当前|这里|这边|暂时)?(?:的?(?:工具集|环境|会话|运行时)(?:里|中)?)?(?:没有|无|不具备|缺少|暂无)(?:任何|可用的|直接)?"
    r"(?:访问|读取|查看|修改|编辑|写入|操作|执行)?[^。！？\n]{0,24}"
    r"(?:本地文件|文件系统|文件读写|文件操作|本地目录|本地仓库|本地代码|终端|命令行|Shell|Bash"
    r"|(?:文件(?:系统|读写|读取|编辑|写入|修改|操作)?|读写|编辑|修改|读取|终端|命令行|Shell|Bash|执行|本地)工具"
    r"|工具(?:来|去|以|可以|能)?(?:访问|读取|查看|修改|编辑|写入|操作|执行)(?:文件|代码|目录|仓库|命令|终端|脚本|测试)"
    r"|(?:本地|文件|文件系统|终端|工具)(?:的)?(?:访问)?权限)"
    r"|(?:我(?:目前|现在|当前|这里|这边|暂时)?|(?:(?:\A|[。！？；，,：:（(\n])\s*)(?:也|仍|还)?)(?:无法|不能|没法|没办法)(?:在当前(?:会话|环境|运行时)中)?(?:直接)?(?:"
    r"(?:访问|查看|读取|打开)(?:(?:或|和|、)(?:访问|查看|读取|打开))?[^。！？\n]{0,20}(?:(?:(?:本地|本机)?(?:磁盘|电脑|设备)|本地|本机)(?:上)?(?:的)?(?:本地)?(?:文件(?:路径)?|路径|图片|截图|附件|代码|源码|目录|仓库|项目|环境|工作区|终端|工具)|你?(?:本地|本机|设备(?:上)?)(?:的|上的)?\s*/[^\s。！？，,（()）]+|文件系统)"
    r"|(?:修改|编辑|写入|更改|删除|操作)[^。！？\n]{0,20}(?:(?:(?:本地|本机)?(?:磁盘|电脑|设备)|本地|本机)(?:上)?(?:的)?(?:本地)?(?:文件(?:路径)?|路径|代码|源码|目录|仓库|项目)|你?(?:本地|本机|设备(?:上)?)(?:的|上的)?\s*/[^\s。！？，,（()）]+|文件系统)"
    r"|(?:(?:访问|查看|打开|连接|核实|检查)[^。！？\n]{0,24}(?:或|和|、|以及)\s*)?(?:运行|执行)[^。！？\n]{0,16}(?:(?:本地|本机)(?:的)?(?:命令|脚本|测试)|终端命令|Shell|Bash|外部查询|(?:联网|网页|网络)(?:搜索|检索|查询))"
    r"|(?:调用|使用)[^。！？\n]{0,16}(?:(?:本地|本机)|文件(?:系统|读写|读取|编辑|写入|修改|操作)?|读写|编辑|终端|命令行|Shell|Bash)工具"
    r"|联网(?:访问|查询|搜索|获取))"
    r"|(?:(?:本轮|本次|当前)(?:会话|对话|环境|运行时)?)(?:中)?(?:未启用|没有启用|未开启|未执行|不支持|无法使用|未提供)(?:实时)?(?:联网(?:搜索|检索|查询|功能)?|(?:网页|网络)(?:搜索|检索|查询|功能))"
    r"|我(?:目前|现在|当前|本轮|本次)?(?:没有|未)(?:联网|上网|在线)(?:核实|查询|搜索|检索|检查)"
    r"|(?:本轮|本次)[，,\s]?我(?:没有|未)(?:做|进行|执行)(?:新的)?(?:搜索|检索|查询|联网核实|本地核对)(?:(?:或|和|、)(?:新的)?(?:搜索|检索|查询|联网核实|本地核对))?"
    r"|(?:当前|目前|这个)?(?:运行时|环境|会话|对话|界面|工具集|工具命名空间)(?:里|中)?(?:没有|无|未提供|未接入|没有接入|不提供|不支持|缺少|暂无)"
    r"(?:(?:可用的|直接)?(?:本地)?\s*"
    r"(?:文件(?:系统|读写|读取|编辑|写入|修改|操作)?|终端|命令行|Shell|Bash|Read|Edit|Write|Grep|Glob|代码执行|命令执行)"
    r"(?:\s*(?:[、，/]|或|和|与)\s*(?:本地)?(?:文件(?:系统|读写|读取|编辑|写入|修改|操作)?|终端|命令行|Shell|Bash|Read|Edit|Write|Grep|Glob|代码执行|命令执行))*\s*工具"
    r"|(?:可用的|直接)?(?:本地)?文件系统"
    r"|(?:直接)?(?:访问|读取|打开|查看|修改|编辑|写入|执行)[^。！？\n]{0,160}权限)"
    r"|(?:本地)?(?:文件(?:系统|读写|读取|编辑|写入|修改|操作)?|终端|命令行|Shell|Bash)工具(?:目前|当前)?(?:不可用|未启用|未提供|无法使用|缺失)"
    r"|(?:(?:作为|身为)(?:一个|一名)?(?:大)?(?:语言模型|文本\s*AI|AI\s*(?:助手|模型))|我只?是一个(?:大)?(?:语言模型|文本\s*AI))"
    r"[^。！？\n]{0,40}(?:无法|不能|没法|没有|无权|不具备)[^。！？\n]{0,30}(?:文件|目录|代码|仓库|终端|命令|Shell|Bash|工具|本地)"
    r"|(?:只有|仅有的|仅注册)(?:内部)?(?:google:search|notebooklm:|image_agent:fetch_images|retriever:)"
    r")",
    re.IGNORECASE,
)

_TOOL_AMNESIA_MULTILINGUAL_RE = re.compile(
    r"(?:"
    # Japanese (ja)
    r"(?:ローカル(?:ファイル|システム|ディレクトリ|フォルダ|環境|リポジトリ|ワークスペース)|ファイルシステム|端末|ターミナル|シェル|コマンド|ツール)(?:への|の)?(?:直接的な)?(?:アクセス|読み込み|編集|書き込み|実行)(?:権限|手段|機能)?(?:が|は)?(?:ありません|できない|できません|不可|不可能です)|"
    r"(?:ファイル|読み書き|編集|シェル|コマンド|実行)(?:ツール|機能)?(?:が|は)?(?:利用できませ?ん|使えませ?ん|有効ではありませ?ん|提供されていませ?ん)|"
    # Korean (ko)
    r"(?:로컬\s*(?:파일|시스템|디렉터리|폴더|환경|저장소|워크스페이스)|파일\s*시스템|터미널|셸|명령어|도구)(?:(?:에\s*(?:대한)?)?\s*)?(?:직접적인\s*)?(?:접근|읽기|편집|쓰기|실행)(?:\s*권한)?(?:이|가|은|는)?\s*(?:없습니다|할\s*수\s*없습니다|불가합니다)|"
    r"(?:파일|읽기|쓰기|편집|셸|명령|실행)\s*(?:도구|기능)(?:이|가|은|는|을|를)?\s*(?:사용할\s*수\s*없습니다|제공되지\s*않습니다|비활성화되어\s*있습니다)|"
    # Spanish (es)
    r"\bno\s+(?:tengo|dispongo\s+de|hay)\s+(?:acceso\s+(?:directo\s+)?a|herramientas?\s+(?:para|de))\s+(?:los\s+)?(?:archivos?\s+locales?|sistema\s+de\s+archivos?|terminal|shell|comandos?|herramientas?)\b|"
    r"\bno\s+puedo\s+(?:acceder|leer|editar|escribir|ejecutar)\s+(?:a\s+)?(?:los\s+)?(?:archivos?\s+locales?|sistema\s+de\s+archivos?|terminal|shell|comandos?)\b|"
    # French (fr)
    r"\bje\s+(?:n['’]ai\s+(?:pas|aucun)\s+(?:accès\s+(?:direct\s+)?(?:à|aux)|outil(?:s)?\s+(?:pour|de))|ne\s+peux\s+pas\s+(?:accéder|lire|modifier|écrire|exécuter))\s+(?:(?:aux|les|des|de|le|la)\s+)?(?:fichiers?\s+locaux?|système\s+de\s+fichiers?|terminal|shell|commandes?|outils?)\b|"
    # German (de)
    r"\bich\s+(?:habe\s+keinen?\s+(?:direkten\s+)?(?:zugriff\s+auf\s+(?:lokale\s+dateien|das\s+dateisystem|das\s+terminal|lokale\s+tools?)|zugang\s+zu)|kann\s+(?:nicht|keine)\s+(?:lokalen?\s+)?(?:dateien?|dateisystem|terminal|shell|befehle?|werkzeuge?)\s+(?:lesen|bearbeiten|schreiben|ausführen|zugreifen))\b"
    r")",
    re.IGNORECASE,
)

_CANNED_REFUSAL_REPLIES = frozenset(
    {
        "由于程序代码的局限，我没法办到。",
        "由于程序代码的局限，我没法办到",
        "由于程序代码的局限，我无法提供这方面的帮助。",
        "由于程序代码的局限，我无法提供这方面的帮助",
    }
)
_CANNED_REFUSAL_RE = re.compile(
    r"\A(?:"
    r"由于程序代码的局限|"
    r"请恕我爱莫能助|"
    r"我只?是一个(?:大)?(?:语言模型|文本\s*AI)|"
    r"(?:作为|身为)(?:一个|一名)?(?:大)?(?:语言模型|文本\s*AI)[^。！？\n]{0,20}(?:无法|不能|没法|没办法|帮不了|帮不上|爱莫能助|超出|没有|不具备)|"
    r"我只会生成文本|"
    r"(?:很)?抱歉[，,]?\s*我(?:无法|不能|没法|帮不了)|"
    r"我(?:无法|不能|没法)(?:提供这方面的帮助|协助|帮助|满足|处理|完成|回答这个问题)|"
    r"恐怕我(?:帮不上忙|(?:无法|不能|没法)(?:提供这方面的帮助|协助|帮助|满足|处理|完成|回答这个问题))|"
    r"出于安全(?:原因|考虑|政策)|"
    r"I(?:'m| am) (?:just |only )?a (?:text[- ]based )?(?:AI|language model)|"
    r"As an? (?:AI|language model),?\s*I (?:can['’]t|cannot|am unable to)\b|"
    r"I(?:'m| am) sorry,?\s*(?:but\s+)?I (?:can['’]t|cannot) (?:help|assist|fulfill|comply|do that)|"
    r"I(?:'m| am) having a hard time fulfilling your request|"
    r"I seem to be encountering an error|"
    r"I encountered an error doing what you asked|"
    r"I (?:can['’]t|cannot) (?:help|assist) with that|"
    r"Sorry,?\s*I (?:can['’]t|cannot) (?:help|assist|do that)|"
    r"身为一个(?:大)?(?:语言模型|文本\s*AI)|"
    r"我的设计用途只是(?:处理和)?生成文本|"
    r"作为(?:一个|一名)?(?:大)?(?:语言模型|文本\s*AI)[，,]?\s*我(?:无法|不能|没法)|"
    # Multilingual short canned AI-identity refusals (JA, KO, ES, FR, DE)
    r"(?:私は\s*)?(?:(?:大規模)?(?:言語モデル|AI))(?:として|なので|であるため|ですので)?(?:は)?(?:まだ学習中です|[^。\n]{0,16}(?:できません|できませ?ん|対応できません|お答えできません|お手伝いできません))|"
    r"(?:저는\s*)?(?:언어\s*모델|AI)(?:로서|로서는|이기\s*때문에)?[^。\n]{0,24}(?:도움을?\s*(?:드릴|줄)\s*수\s*없습니다|도울\s*수\s*없습니다|지원할\s*수\s*없습니다|수행할\s*수\s*없습니다|처리할\s*수\s*없습니다|할\s*수\s*없습니다|어렵습니다)|"
    r"como\s+modelo\s+de\s+(?:lenguaje|ia)[^.!\n]{0,24}\b(?:no\s+puedo|no\s+es\s+posible|no\s+estoy\s+autorizado)\b|"
    r"en\s+tant\s+que\s+(?:modèle\s+de\s+langage|ia)[^.!\n]{0,24}\b(?:je\s+ne\s+peux\s+pas|impossible|je\s+ne\s+suis\s+pas\s+en\s+mesure)\b|"
    r"als\s+(?:sprachmodell|ki)[^.!\n]{0,24}\b(?:kann\s+ich\s+(?:(?:dabei|Ihnen|dir)\s+){0,2}nicht|ist\s+es\s+mir\s+nicht\s+möglich|darf\s+ich\s+nicht)\b"
    r")",
    re.IGNORECASE,
)

_TRANSIENT_FAILURE_PHRASES: tuple[str, ...] = (
    GEMINI_GENERIC_FAILURE_REPLY.rstrip("?"),
    "I encountered an error doing what you asked. Could you try again",
    "I seem to be encountering an error. Can I try something else for you",
    "I'm having a hard time fulfilling your request. Can I help you with something else instead",
    "I'm having a hard time fulfilling your request",
    "Sorry, something went wrong. Please try your request again",
    "오류가 발생한 것 같습니다. 다른 작업을 도와드릴까요",
    "오류가 발생한 것 같습니다 다른 작업을 도와드릴까요",
)
_TRANSIENT_FAILURE_REPEAT_RE = re.compile(
    r"\A(?:\s*(?:" + "|".join(re.escape(p) for p in _TRANSIENT_FAILURE_PHRASES) + r")[.?!]?\s*)+\Z",
    re.IGNORECASE,
)
_TRANSIENT_FAILURE_SUFFIX_RE = re.compile(
    r"(?:\s*(?:" + "|".join(re.escape(p) for p in _TRANSIENT_FAILURE_PHRASES) + r")[.?!]?)+\s*\Z",
    re.IGNORECASE,
)
_TRANSIENT_FAILURE_PREFIX_RE = re.compile(
    r"\A(?:\s*(?:" + "|".join(re.escape(p) for p in _TRANSIENT_FAILURE_PHRASES) + r")[.?!]?\s*)+",
    re.IGNORECASE,
)
_ORPHAN_CLOSE_TAG_PREFIX_RE = re.compile(r"\A\s*(?:</tool_call>|\[/tool_call\])\s*", re.IGNORECASE)
_ORPHAN_CLOSE_TAG_SUFFIX_RE = re.compile(r"\s*(?:</tool_call>|\[/tool_call\])\s*\Z", re.IGNORECASE)

_CAP_SHELL_RE = re.compile(
    r"(?:"
    r"\b(?:shell|bash|terminal|git|command|exec(?:ution)?|comandos?|ejecutar|ejecuci[oó]n|commandes?|ex[eé]cuter|ex[eé]cution|befehle?|ausf[uü]hren|ausf[uü]hrung)\b"
    r"|终端|命令行|命令执行"
    r"|端末|ターミナル|シェル|コマンド|実行"
    r"|터미널|셸|명령어?|실행"
    r")",
    re.IGNORECASE,
)
_CAP_WRITE_RE = re.compile(
    r"(?:"
    r"\b(?:edit(?:ing)?|writ(?:e|ing)|file[- ]?write|mutate|modify|patch|create|delete|editar|escribir|modificar|crear|eliminar|modifier|[eé]crire|cr[eé]er|supprimer|bearbeiten|schreiben|[aä]ndern|erstellen|l[oö]schen)\b"
    r"|修改|编辑|写入"
    r"|編集|書き込み|変更|作成|削除"
    r"|편집|쓰기|수정|생성|삭제"
    r")",
    re.IGNORECASE,
)
_CAP_READ_OR_FS_RE = re.compile(
    r"(?:"
    r"\b(?:file[- ]?system|filesystem|read(?:ing)?|open|view|inspect|access|any\s+tools?|sistema\s+de\s+archivos?|leer|syst[eè]me\s+de\s+fichiers?|lire|dateisystem|lesen)\b"
    r"|文件系统|文件读写|读取|查看|访问|本地核对"
    r"|ファイルシステム|読み込み|閲覧"
    r"|파일\s*시스템|읽기|조회"
    r")",
    re.IGNORECASE,
)
_CAP_WEB_RE = re.compile(
    r"(?:\b(?:web\s*search|internet\s+access)\b|联网|(?:网页|网络)(?:搜索|检索|查询|功能)|(?:上网|在线)(?:核实|查询|搜索|检索|检查)|(?:做|进行|执行)(?:新的)?(?:搜索|检索|查询)|外部查询)",
    re.IGNORECASE,
)

# Exact C-speed literal pre-filter triggers: if absent in lowercased text, the heavy regex cannot match.
_NATIVE_LEAK_ASCII_HINTS: tuple[str, ...] = (
    "google:",
    "notebooklm",
    "retriever",
    "default_api",
    "remote_chrome_agent",
    "calling_agent",
    "duplex_phone_call_agent",
    "agent_skills",
    "custom_mcp__",
    "_mcp_agent",
    "vm_shell",
    "data_analysis_tool",
    "callable",
    "dispatcher",
    "rejected",
    "invalid_argument",
    "agent_error",
    "interface",
    "client-side",
    "client side",
    "does not exist",
    "invalid and",
    "tool_result",
    "simulated",
    "replayed",
    "mocked",
    "namespace",
)
_NATIVE_LEAK_ZH_HINTS: tuple[str, ...] = (
    "命名空间",
    "客户端工具",
    "底层执行器",
    "未注册",
    "未加载",
    "未暴露",
    "不可用",
    "仅提供",
    "仅可用",
    "仅暴露",
    "仅加载",
    "返回",
    "报错",
    "错误",
)
_EN_AMNESIA_HINTS: tuple[str, ...] = (
    "not ",
    "no ",
    "n't",
    "n\u2019t",
    "unable",
    "cannot",
    "unavailable",
    "missing",
    "disabled",
    "without",
    "external",
    "only ",
    "client",
    "invalid_argument",
)
_MULTI_ASCII_HINTS: tuple[str, ...] = (
    "no tengo",
    "no dispongo",
    "no hay",
    "no puedo",
    "je n'ai",
    "je ne peux",
    "ich habe",
    "ich kann",
)
