from typing import Literal, Optional
from urllib.parse import urlparse
from pydantic import BaseModel, ConfigDict, Field, field_validator


class Posting(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    job_id: str = Field(min_length=1, max_length=100, pattern=r'^[\w.-]+$')
    title: str = Field(min_length=1, max_length=160)
    company: str = Field(default='Company not listed', min_length=1, max_length=120)
    location: str = Field(default='Location not listed', min_length=1, max_length=120)
    work_type: Literal['Remote', 'Hybrid', 'On-site', 'Not specified'] = 'Not specified'
    salary: str = Field(default='', max_length=100)
    description: str = Field(min_length=60, max_length=20_000)
    url: Optional[str] = Field(default=None, max_length=2000)

    @field_validator('url')
    @classmethod
    def safe_url(cls, value):
        if value is not None:
            parsed = urlparse(value)
            if parsed.scheme not in ('https', 'http') or not parsed.hostname or parsed.username or parsed.password:
                raise ValueError('Job links must be public HTTP(S) URLs')
        return value


class Preferences(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    priorities: str = Field(default='', max_length=1000)
    location: str = Field(default='', max_length=120)
    work_type: Literal['Any', 'Remote', 'Hybrid', 'On-site'] = 'Any'
    pipeline: Literal['orchestrated', 'single'] = 'orchestrated'
