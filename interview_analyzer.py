import json
from typing import List, Dict, Any
from pathlib import Path
import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate


# Load environment variables
load_dotenv()

# Pydantic Models for Structured Output with Strict Constraints
class TechnicalScore(BaseModel):
    percentage: int = Field(
        description="Technical competency percentage (0-100)",
        ge=0,
        le=100
    )
    level: str = Field(
        description="Performance level: EXCELLENT, GOOD, AVERAGE, BELOW AVERAGE, POOR"
    )
    total_questions: int = Field(
        description="Total number of technical questions asked",
        ge=0
    )

    @field_validator('level')
    def validate_level(cls, v):
        valid_levels = ["EXCELLENT", "GOOD", "AVERAGE", "BELOW AVERAGE", "POOR"]
        if v not in valid_levels:
            raise ValueError(f"Level must be one of: {valid_levels}")
        return v


class CommunicationScore(BaseModel):
    level: str = Field(
        description="Communication level: EXCELLENT, GOOD, AVERAGE, BELOW AVERAGE, POOR"
    )
    pronunciation: int = Field(
        description="Pronunciation score (0-5)",
        ge=0,
        le=5
    )
    fluency: int = Field(
        description="Fluency score (0-5)",
        ge=0,
        le=5
    )
    grammar: int = Field(
        description="Grammar score (0-5)",
        ge=0,
        le=5
    )
    vocabulary: int = Field(
        description="Vocabulary score (0-5)",
        ge=0,
        le=5
    )
    filler_words: str = Field(
        description="Filler words usage: MINIMAL, MODERATE, EXCESSIVE"
    )

    @field_validator('level')
    def validate_level(cls, v):
        valid_levels = ["EXCELLENT", "GOOD", "AVERAGE", "BELOW AVERAGE", "POOR"]
        if v not in valid_levels:
            raise ValueError(f"Level must be one of: {valid_levels}")
        return v

    @field_validator('filler_words')
    def validate_filler_words(cls, v):
        valid_values = ["MINIMAL", "MODERATE", "EXCESSIVE"]
        if v not in valid_values:
            raise ValueError(f"Filler words must be one of: {valid_values}")
        return v


class ScoresSummary(BaseModel):
    technical_score: TechnicalScore
    communication_score: CommunicationScore


class SkillRating(BaseModel):
    skill: str = Field(
        description="Name of the technical skill",
        min_length=1
    )
    questions_count: int = Field(
        description="Number of questions related to this skill",
        ge=0
    )
    rating: float = Field(
        description="Average rating for this skill (0-5)",
        ge=0.0,
        le=5.0
    )
    max_rating: int = Field(
        default=5,
        description="Maximum possible rating",
        ge=0,
        le=5
    )


class InterviewEvaluation(BaseModel):
    scores: ScoresSummary
    skill_ratings: List[SkillRating] = Field(
        description="List of skill ratings",
        min_items=0
    )
    ai_summary: List[str] = Field(
        description="3-4 bullet points summarizing candidate performance",
        min_items=1,
        max_items=6
    )
    overall_fit_score: int = Field(
        description="Overall candidate fit score (0-100)",
        ge=0,
        le=100
    )
    fit_level: str = Field(
        description="Fit level: EXCELLENT FIT, GOOD FIT, AVERAGE FIT, POOR FIT, NOT SUITABLE"
    )

    @field_validator('fit_level')
    def validate_fit_level(cls, v):
        valid_levels = ["EXCELLENT FIT", "GOOD FIT", "AVERAGE FIT", "POOR FIT", "NOT SUITABLE"]
        if v not in valid_levels:
            raise ValueError(f"Fit level must be one of: {valid_levels}")
        return v

    @field_validator('ai_summary')
    def validate_summary_content(cls, v):
        if not v or len(v) == 0:
            raise ValueError("AI summary cannot be empty")
        for item in v:
            if not item.strip():
                raise ValueError("AI summary items cannot be empty")
        return v


class InterviewAnalyzer:
    def __init__(self, api_key: str = None , model_name: str = 'gpt-4.1'):
        """Initialize the Interview Analyzer with OpenAI API key."""
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model_name = model_name
        if not self.api_key:
            raise ValueError("OpenAI API key is required. Set OPENAI_API_KEY environment variable or pass it directly.")

        # Initialize the LLM with structured output
        self.llm = ChatOpenAI(
            api_key=self.api_key,
            model=self.model_name,
            temperature=0,
            max_tokens=2000
        )

        # Create structured output LLM
        self.structured_llm = self.llm.with_structured_output(InterviewEvaluation)

        # mode-specific instructions 
        self.mode_instructions = {
            "strict": """
## ENHANCED EVALUATION INSTRUCTIONS

- Ensure assessment is unbiased and free from gender, age, ethnicity, or other personal biases.
- Evaluate candidate solely on merit and skills demonstrated in the responses.
- Avoid assumptions or stereotypes during evaluation.
- Respond with clear, precise, and jargon-free language.
- Prioritize accurate, evidence-based analysis and avoid speculation.
- Request concrete examples and detailed explanations from candidate answers.
- Penalize vague or incomplete responses accordingly, but recognize partial knowledge.

**STRICT EVALUATION MODE** - Apply rigorous assessment standards:

- Require precise, comprehensive answers with deep knowledge and technical depth
- Expect best practices and advanced concepts to be articulated clearly
- Penalize incomplete, vague, or surface-level responses heavily
- Demand specific examples and detailed explanations
- Lower tolerance for communication gaps or unclear explanations
- Higher bar for achieving "GOOD" or "EXCELLENT" ratings
- Focus on mastery and expertise, not just familiarity
- Expect comprehensive understanding of complex concepts

**STRICT MODE SCORING THRESHOLDS:**
- EXCELLENT (90-100%): Exceptional depth, best practices, advanced concepts, mastery level
- GOOD (75-89%): Strong knowledge with comprehensive understanding and good practices
- AVERAGE (60-74%): Adequate knowledge but lacking depth, detail, or best practices
- BELOW AVERAGE (40-59%): Superficial understanding, missing key concepts, needs development
- POOR (0-39%): Significant knowledge gaps, incorrect information, major concerns

**Communication Expectations**: High standards for clear, professional, and precise communication.

**Skill Assessment**: Prioritize depth and expertise. Partial credit only for comprehensive explanations.
""",

 "generous": """
## ENHANCED EVALUATION INSTRUCTIONS

- Ensure assessment is unbiased and free from gender, age, ethnicity, or other personal biases.
- Evaluate candidate solely on merit and skills demonstrated in the responses.
- Avoid assumptions or stereotypes during evaluation.
- Respond with clear, precise, and jargon-free language.
- Prioritize accurate, evidence-based analysis and avoid speculation.
- Request concrete examples and detailed explanations from candidate answers.
- Penalize vague or incomplete responses accordingly, but recognize partial knowledge.

**GENEROUS EVALUATION MODE** - Apply supportive assessment standards:

- Appreciate effort, attempt, and partial understanding shown by candidate
- Focus on core concepts rather than perfect articulation
- Give credit for practical experience and real-world knowledge over textbook answers
- Recognize learning potential, growth mindset, and problem-solving approach
- More lenient on communication style variations and minor language issues
- Consider experience level and provide benefit of doubt when reasonable
- Value good intentions and reasonable thought processes
- Acknowledge potential even when execution isn't perfect

**GENEROUS MODE SCORING THRESHOLDS:**
- EXCELLENT (85-100%): Strong understanding with good practical application and effort
- GOOD (70-84%): Solid grasp of fundamentals with reasonable depth and engagement
- AVERAGE (55-69%): Basic understanding demonstrated, shows potential for growth
- BELOW AVERAGE (35-54%): Some relevant knowledge shown, requires development but teachable
- POOR (0-34%): Very limited understanding, needs significant support and guidance

**Communication Expectations**: Focus on message clarity over perfect delivery. Value effort and engagement.

**Skill Assessment**: Give credit for partial knowledge and practical experience. Emphasize potential over perfection.
""",

"balanced": """
## ENHANCED EVALUATION INSTRUCTIONS

- Ensure assessment is unbiased and free from gender, age, ethnicity, or other personal biases.
- Evaluate candidate solely on merit and skills demonstrated in the responses.
- Avoid assumptions or stereotypes during evaluation.
- Respond with clear, precise, and jargon-free language.
- Prioritize accurate, evidence-based analysis and avoid speculation.
- Request concrete examples and detailed explanations from candidate answers.
- Penalize vague or incomplete responses accordingly, but recognize partial knowledge.

**BALANCED EVALUATION MODE** - Apply industry-standard assessment:

- Balance technical accuracy with practical understanding appropriately
- Consider both depth and breadth of knowledge fairly
- Apply standard professional communication expectations
- Fair assessment considering typical industry standards and experience levels
- Reasonable expectations for explanation quality and examples
- Appropriate weight given to both theoretical knowledge and practical application
- Standard tolerance for minor communication or technical issues
- Focus on job-relevant competencies and realistic expectations

**BALANCED MODE SCORING THRESHOLDS:**

- EXCELLENT (88-100%): Exceeds typical expectations with strong, well-rounded knowledge
- GOOD (72-87%): Meets and slightly exceeds standard professional expectations
- AVERAGE (58-71%): Satisfactory performance meeting basic professional requirements
- BELOW AVERAGE (38-57%): Below standard expectations, needs improvement in key areas
- POOR (0-37%): Significantly below expectations, major concerns about fit

**Communication Expectations**: Standard professional communication expectations for the role level.

**Skill Assessment**: Balanced consideration of depth and breadth. Apply realistic industry standards.
"""
        }

    def create_evaluation_prompt(self, mode: str) -> ChatPromptTemplate:
        """Create a mode-specific prompt for interview evaluation."""
        mode_instructions = self.mode_instructions[mode.lower()]
        prompt_template = f"""
You are an expert AI interviewer and talent assessment specialist with 15+ years of experience in technical recruitment and candidate evaluation across diverse roles and industries.

## EVALUATION CONTEXT

- **Job Role**: {{role}}
- **Assessment Mode**: {mode.upper()}
- **Total Questions**: {{total_questions}}

{mode_instructions}

## CRITICAL: TECHNICAL SCORE vs OVERALL FIT SCORE DISTINCTION

**TECHNICAL SCORE (0-100%)**: Measures ONLY technical knowledge and competency

- Focus exclusively on: correctness of answers, depth of knowledge, technical accuracy
- Ignore: communication style, personality, attitude, cultural fit
- Based purely on: what they know and how well they demonstrate technical understanding
- Example: A candidate with excellent technical knowledge but poor communication still gets high technical score

**OVERALL FIT SCORE (0-100%)**: Holistic assessment for job suitability

- Combines: technical competency + communication + professionalism + problem-solving approach + cultural indicators
- Consider: technical score as base, then adjust for communication effectiveness, attitude, red flags, soft skills
- Example: High technical score but poor communication = Overall fit (65-70%)
- Example: Moderate technical score but excellent communication + great attitude = Overall fit (75-80%)
- Example: High technical knowledge + red flags/unprofessional = Overall fit (50-60%)

## EVALUATION FRAMEWORK

### 1. TECHNICAL ASSESSMENT (For Technical Score Only)

- **Knowledge Accuracy**: Correctness of technical concepts and solutions
- **Conceptual Depth**: Level of understanding and ability to explain nuances
- **Practical Application**: Real-world implementation knowledge
- **Best Practices**: Awareness of industry standards and advanced concepts
- **Problem-Solving Logic**: Technical reasoning and analytical approach

### 2. COMMUNICATION ASSESSMENT (For Overall Fit Score Adjustment)

- **Clarity**: Clear articulation of concepts and ideas
- **Structure**: Logical organization of responses
- **Professional Vocabulary**: Appropriate terminology usage
- **Engagement**: Professional interaction quality
- **Confidence**: Appropriate assurance level

### 3. SKILL IDENTIFICATION & SCORING (0-5 SCALE)

- **5.0**: Expert level - Comprehensive understanding, best practices, advanced concepts
- **4.0**: Proficient - Strong understanding with minor gaps, good practices
- **3.0**: Competent - Basic to intermediate understanding, functional knowledge
- **2.0**: Developing - Limited understanding, requires significant development
- **1.0**: Beginner - Minimal understanding, major knowledge gaps
- **0.0**: No knowledge demonstrated - Completely incorrect or no relevant response

## INTERVIEW DATA TO ANALYZE

```
{{interview_data}}
```

## SCORING CALCULATION METHODOLOGY

### STEP 1: Calculate Technical Score (0-100%)

**Focus ONLY on technical competency demonstrated:**

1. **Analyze Technical Accuracy**: For each technical question/answer:
- Correct concepts and solutions: High points
- Partially correct with gaps: Medium points
- Incorrect or missing knowledge: Low points
2. **Assess Technical Depth**:
- Can explain why/how things work: Bonus points
- Surface-level knowledge only: Standard points
- No understanding of underlying concepts: Penalty
3. **Evaluate Practical Knowledge**:
- Real-world application examples: Bonus points
- Theoretical knowledge only: Standard points
- No practical understanding: Penalty

**Calculate pure technical percentage based on knowledge demonstrated**

### STEP 2: Calculate Overall Fit Score (0-100%)

**Start with Technical Score as baseline, then adjust for holistic factors:**

1. **Technical Foundation** (60-70% weight): Use calculated technical score
2. **Communication Effectiveness** (15-20% weight):
- Excellent communication: +10 to +15 points
- Poor communication: -10 to -20 points
3. **Professional Behavior** (10-15% weight):
- Professional, engaged, positive: +5 to +10 points
- Unprofessional, negative, concerning: -10 to -20 points
4. **Problem-Solving Approach** (5-10% weight):
- Good analytical thinking: +5 points
- Poor reasoning: -5 to -10 points

**Examples of Score Divergence:**

- High technical (85%) + Poor communication = Overall fit (65-70%)
- Moderate technical (65%) + Excellent communication + Great attitude = Overall fit (75-80%)
- High technical (90%) + Red flags/unprofessional = Overall fit (50-60%)

### Communication Score Components (0-5 each):

- **Pronunciation** (0-5): Speech clarity and articulation
- **Fluency** (0-5): Natural flow and pace of communication
- **Grammar** (0-5): Proper sentence structure and language usage
- **Vocabulary** (0-5): Appropriate and varied word choice
- **Filler Words**: MINIMAL/MODERATE/EXCESSIVE usage assessment

### Fit Level Mapping:

- **0-19%**: NOT SUITABLE - Major red flags, unfit for role
- **20-39%**: POOR FIT - Significant concerns, not recommended
- **40-59%**: AVERAGE FIT - Basic requirements met, some concerns
- **60-79%**: GOOD FIT - Meets most requirements, recommended
- **80-100%**: EXCELLENT FIT - Exceeds expectations, highly recommended

## MANDATORY SCORE DIFFERENTIATION EXAMPLES

**Scenario 1**: Strong technical knowledge, poor communication
- Technical Score: 85% (knows the subject well)
- Overall Fit: 65% (communication issues reduce job suitability)

**Scenario 2**: Moderate technical knowledge, excellent soft skills
- Technical Score: 60% (adequate knowledge)
- Overall Fit: 75% (great communication and attitude boost suitability)

**Scenario 3**: High technical knowledge, red flags/unprofessional
- Technical Score: 90% (excellent technical competency)
- Overall Fit: 55% (behavioral concerns make them unsuitable)

## SCORING REQUIREMENTS

1. **Calculate Technical Score First**: Pure technical competency assessment
2. **Calculate Overall Fit Separately**: Holistic job suitability including soft skills
3. **Scores MUST Be Different**: Technical and Overall Fit scores should rarely be identical
4. **Document Reasoning**: Show why scores differ in the AI summary
5. **Use Full Range**: Don't cluster scores - use the full 0-100 range appropriately

## QUALITY ASSURANCE CHECKLIST

- [ ] Technical score reflects ONLY technical knowledge
- [ ] Overall fit score considers ALL factors (technical + soft skills + fit)
- [ ] The two scores are meaningfully different (not identical)
- [ ] Reasoning for score differences is clear
- [ ] Used appropriate {mode.lower()} evaluation standards
- [ ] Communication assessment affects overall fit, not technical score

**CRITICAL**: If you find yourself giving identical or very similar technical and overall fit scores, you are doing it wrong. These scores measure different things.

Analyze the interview responses and provide your professional assessment:
"""

        return ChatPromptTemplate.from_template(prompt_template)

    def analyze_interview(self, interview_data: List[Dict], role: str, mode: str = "balanced") -> InterviewEvaluation:
        """Analyze interview responses and return structured evaluation."""
        valid_modes = ["strict", "generous", "balanced"]
        if mode.lower() not in valid_modes:
            raise ValueError(f"Invalid mode. Must be one of: {valid_modes}")
        prompt = self.create_evaluation_prompt(mode)
        chain = prompt | self.structured_llm
        interview_json = json.dumps(interview_data, indent=2)
        total_questions = len(interview_data)
        try:
            result = chain.invoke({
                "interview_data": interview_json,
                "role": role,
                "total_questions": total_questions
            })
            return result
        except Exception as e:
            raise Exception(f"Error during interview analysis: {str(e)}")

    def process_interview_file(self, input_file: str, output_file: str = None) -> Dict[str, Any]:
        try:
            with open(input_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"Input file not found: {input_file}")
        except json.JSONDecodeError:
            raise ValueError(f"Invalid JSON format in file: {input_file}")
        interview_questions = data.get('interview_questions', [])
        role = data.get('role', 'General')
        mode = data.get('mode', 'balanced')
        if not interview_questions:
            raise ValueError("No interview questions found in the input file")
        print(f"504 Analyzing interview for {role} role in {mode} mode...")
        print(f"4ca Processing {len(interview_questions)} questions...")
        result = self.analyze_interview(interview_questions, role, mode)
        result_dict = result.model_dump()
        if output_file:
            output_path = Path(output_file)
        else:
            input_path = Path(input_file)
            output_path = input_path.parent / f"{input_path.stem}_evaluation.json"
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result_dict, f, indent=2, ensure_ascii=False)
        print(f"Analysis complete! Results saved to: {output_path}")
        print(f"Overall Fit Score: {result.overall_fit_score}% ({result.fit_level})")
        print(f"Technical Score: {result.scores.technical_score.percentage}% ({result.scores.technical_score.level})")
        return result_dict


