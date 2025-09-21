import os
import json
import time
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import warnings
import logging
warnings.filterwarnings("ignore", category=DeprecationWarning)

from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import tweepy
import sqlite3
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

load_dotenv()

# Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash-lite", 
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.3
)

# User Interest Configuration - Generic Categories
USER_INTERESTS = {
    "technology": [
        "Java", "Spring Boot", "Backend Development", "System Design",
        "Microservices", "API Design", "Database Design", "Architecture",
        "AI Agents", "LangChain", "LangGraph", "Machine Learning",
        "Artificial Intelligence", "GenAI", "LLM", "RAG", "Vector Databases",
        "Software Engineering", "DevOps", "Cloud Computing", "Kubernetes",
        "Python", "Docker", "AWS"
    ],
    "politics": [
        "Indian Politics", "BJP", "Congress", "Election", "Parliament",
        "Modi", "Rahul Gandhi", "Lok Sabha", "Rajya Sabha", "Supreme Court",
        "Constitution", "Democracy", "Governance", "Policy", "Budget",
        "International Relations", "Diplomacy", "Foreign Policy"
    ],
    "entertainment": [
        "Bollywood", "Hindi Films", "Web Series", "Netflix", "Amazon Prime",
        "Disney+ Hotstar", "OTT Platform", "Indian Cinema", "Hollywood",
        "TV Shows", "Movies", "Actors", "Directors", "Film Industry",
        "Entertainment News", "Celebrity", "Box Office", "Reviews"
    ],
    "business": [
        "Startup", "Investment", "Stock Market", "IPO", "Funding",
        "Entrepreneurship", "Business Strategy", "Market Analysis",
        "Economy", "Finance", "Banking", "Cryptocurrency", "Blockchain"
    ],
    "sports": [
        "Cricket", "IPL", "Football", "Olympics", "Tennis", "Badminton",
        "Hockey", "Sports News", "Indian Sports", "World Cup"
    ],
    "frameworks_and_tools": [
        "Spring Framework", "Spring Boot", "Hibernate", "JPA",
        "LangChain", "LangGraph", "TensorFlow", "PyTorch", "FastAPI",
        "React", "Angular", "Vue.js", "MongoDB", "PostgreSQL"
    ]
}

# No user-based filtering - focus purely on content quality and interests

# Pydantic Models for Structured Outputs
class TweetAnalysis(BaseModel):
    sentiment: str = Field(description="POSITIVE, NEGATIVE, NEUTRAL")
    topics: List[str] = Field(description="Main topics/themes extracted")
    importance_score: int = Field(description="1-10 importance rating")
    relevance_score: int = Field(description="1-10 how relevant to user interests")
    key_entities: List[str] = Field(description="People, companies, hashtags mentioned")
    urgency_indicators: List[str] = Field(description="Reasons why this might be urgent")
    interest_match: List[str] = Field(description="Which user interests this tweet matches")
    summary: str = Field(description="One-sentence summary of the tweet")

class PriorityDecision(BaseModel):
    priority_level: str = Field(description="URGENT, IMPORTANT, NORMAL")
    reasoning: str = Field(description="Why this priority was assigned")
    notification_type: str = Field(description="IMMEDIATE, HOURLY, DAILY")
    action_required: bool = Field(description="Does this need user action?")
    confidence_score: int = Field(description="1-10 confidence in this decision")

class NarrativeUpdate(BaseModel):
    trending_topics: List[str] = Field(description="Currently trending themes")
    narrative_connections: List[str] = Field(description="How this tweet connects to ongoing stories")
    emerging_stories: List[str] = Field(description="New stories this tweet might be starting")
    sentiment_shift: str = Field(description="How this affects overall sentiment")

class NotificationDecision(BaseModel):
    should_notify_now: bool = Field(description="Send immediate notification?")
    notification_message: str = Field(description="Message to send to user")
    include_in_summary: bool = Field(description="Include in daily summary?")
    summary_priority: str = Field(description="HIGH, MEDIUM, LOW for summary")

# Agent Classes
class TwitterWatcherAgent:
    """Agent responsible for fetching tweets from Twitter API"""
    
    def __init__(self):
        # Initialize Twitter API client
        self.twitter_client = tweepy.Client(
            bearer_token=os.getenv("TWITTER_BEARER_TOKEN"),
            consumer_key=os.getenv("TWITTER_API_KEY"),
            consumer_secret=os.getenv("TWITTER_API_SECRET"),
            access_token=os.getenv("TWITTER_ACCESS_TOKEN"),
            access_token_secret=os.getenv("TWITTER_ACCESS_TOKEN_SECRET"),
            wait_on_rate_limit=True
        )
        
        # Initialize database
        self.init_database()
    
    def init_database(self):
        """Initialize SQLite database for storing tweets"""
        conn = sqlite3.connect('twitter_agent.db')
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS tweets (
                id TEXT PRIMARY KEY,
                author_username TEXT,
                text TEXT,
                created_at TEXT,
                public_metrics TEXT,
                processed BOOLEAN DEFAULT FALSE,
                analysis TEXT,
                priority TEXT,
                narrative TEXT,
                notification_sent BOOLEAN DEFAULT FALSE
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def fetch_recent_tweets(self, max_results=10):
        """Fetch recent tweets - Timeline only for free tier"""
        try:
            timeline_tweets = self.fetch_timeline_tweets(max_results)
            if timeline_tweets:
                return timeline_tweets
            else:
                return []
        except Exception as e:
            return []
    
    def fetch_timeline_tweets(self, max_results=5):
        """Fetch from user's home timeline"""
        try:
            self.record_api_call()
            tweets = self.twitter_client.get_home_timeline(
                max_results=max_results,
                tweet_fields=['created_at', 'author_id', 'public_metrics', 'context_annotations'],
                user_fields=['username', 'name', 'verified'],
                expansions=['author_id']
            )
            return self.process_tweet_response(tweets, "timeline")
        except Exception as e:
            return []
    
    def record_api_call(self):
        """Record the time of API call for rate limit tracking"""
        try:
            with open("last_api_call.txt", 'w') as f:
                f.write(datetime.now().isoformat())
        except Exception:
            pass
    
    def process_tweet_response(self, tweets, source="unknown"):
        """Process Twitter API response into standardized format"""
        tweet_data = []
        if tweets.data:
            for tweet in tweets.data:
                # Get author info - Twitter API provides multiple ways
                author_username = "unknown"
                author_name = "Unknown User"
                
                try:
                    if hasattr(tweet, 'username') and tweet.username:
                        author_username = tweet.username
                        author_name = tweet.username
                    elif tweets.includes and 'users' in tweets.includes and hasattr(tweet, 'author_id'):
                        author = next((user for user in tweets.includes['users'] 
                                     if user.id == tweet.author_id), None)
                        if author:
                            author_username = author.username
                            author_name = getattr(author, 'name', author.username)
                except Exception:
                    pass
                
                # Check if this is a retweet and clean the text
                tweet_text = tweet.text
                is_retweet = tweet_text.startswith('RT @')
                
                if is_retweet:
                    try:
                        colon_index = tweet_text.find(': ')
                        if colon_index != -1:
                            original_content = tweet_text[colon_index + 2:].strip()
                            tweet_text = original_content
                            source = f"{source}_retweet"
                    except Exception:
                        pass
                
                tweet_info = {
                    'id': tweet.id,
                    'text': tweet_text,
                    'created_at': tweet.created_at.isoformat(),
                    'author_username': author_username,
                    'author_name': author_name,
                    'public_metrics': json.dumps(tweet.public_metrics),
                    'context_annotations': tweet.context_annotations or [],
                    'source': source,
                    'is_retweet': is_retweet
                }
                tweet_data.append(tweet_info)
                self.store_tweet(tweet_info)
        
        return tweet_data
    
    def get_dummy_tweets(self, max_results=10):
        """Generate dummy tweets for testing without API rate limits"""
        dummy_tweets = [
            {
                'id': 'dummy_1',
                'text': 'Just released Spring Boot 3.2 with amazing performance improvements! New features include enhanced observability and better security. Perfect for enterprise Java applications. #SpringBoot #Java #Backend',
                'created_at': datetime.now().isoformat(),
                'author_username': 'springboot_dev',
                'author_name': 'Spring Boot Developer',
                'public_metrics': json.dumps({'like_count': 245, 'retweet_count': 89, 'reply_count': 34}),
                'context_annotations': [],
                'source': 'dummy',
                'is_retweet': False
            },
            {
                'id': 'dummy_2',
                'text': 'Breaking: New Netflix series "Mumbai Diaries" starring Konkona Sen Sharma gets 8.5 IMDB rating! Critics calling it the best Indian web series of 2024. Must watch! #Netflix #Bollywood #WebSeries',
                'created_at': datetime.now().isoformat(),
                'author_username': 'bollywood_insider',
                'author_name': 'Bollywood News',
                'public_metrics': json.dumps({'like_count': 1200, 'retweet_count': 456, 'reply_count': 123}),
                'context_annotations': [],
                'source': 'dummy'
            },
            {
                'id': 'dummy_3',
                'text': 'System Design tip: When designing microservices, always consider the CAP theorem. You can only guarantee 2 out of 3: Consistency, Availability, Partition tolerance. Choose wisely based on your use case! 🧵',
                'created_at': datetime.now().isoformat(),
                'author_username': 'system_design_guru',
                'author_name': 'System Design Expert',
                'public_metrics': json.dumps({'like_count': 567, 'retweet_count': 234, 'reply_count': 67}),
                'context_annotations': [],
                'source': 'dummy'
            },
            {
                'id': 'dummy_4',
                'text': 'Modi government announces new Digital India initiative with focus on AI and blockchain technology. Budget allocation of ₹50,000 crores for next 5 years. This could transform India\'s tech landscape! #DigitalIndia #Politics',
                'created_at': datetime.now().isoformat(),
                'author_username': 'political_analyst',
                'author_name': 'Political News',
                'public_metrics': json.dumps({'like_count': 890, 'retweet_count': 345, 'reply_count': 156}),
                'context_annotations': [],
                'source': 'dummy'
            },
            {
                'id': 'dummy_5',
                'text': 'LangChain just released version 0.1.0 with major improvements to agent frameworks! New features: - Better memory management - Improved tool calling - Enhanced streaming support Perfect for building AI agents! 🤖',
                'created_at': datetime.now().isoformat(),
                'author_username': 'langchain_dev',
                'author_name': 'LangChain Developer',
                'public_metrics': json.dumps({'like_count': 678, 'retweet_count': 289, 'reply_count': 89}),
                'context_annotations': [],
                'source': 'dummy'
            },
            {
                'id': 'dummy_6',
                'text': 'Just watched "Scam 2003" on SonyLIV. Absolutely brilliant storytelling! Hansal Mehta has outdone himself. The way they\'ve portrayed the Telgi scam is phenomenal. 9/10 rating from me! #WebSeries #IndianCinema',
                'created_at': datetime.now().isoformat(),
                'author_username': 'web_series_reviewer',
                'author_name': 'Entertainment Critic',
                'public_metrics': json.dumps({'like_count': 234, 'retweet_count': 67, 'reply_count': 23}),
                'context_annotations': [],
                'source': 'dummy'
            },
            {
                'id': 'dummy_7',
                'text': 'IPL 2024 auction results are out! Mumbai Indians spent ₹75 crores on new players. Rohit Sharma retained as captain. This could be their comeback year! #IPL #Cricket #Sports',
                'created_at': datetime.now().isoformat(),
                'author_username': 'cricket_expert',
                'author_name': 'Cricket Analyst',
                'public_metrics': json.dumps({'like_count': 1456, 'retweet_count': 567, 'reply_count': 234}),
                'context_annotations': [],
                'source': 'dummy'
            },
            {
                'id': 'dummy_8',
                'text': 'Random tweet about my morning coffee ☕ Nothing special, just a regular day. Weather is nice today.',
                'created_at': datetime.now().isoformat(),
                'author_username': 'random_user',
                'author_name': 'Random Person',
                'public_metrics': json.dumps({'like_count': 5, 'retweet_count': 1, 'reply_count': 2}),
                'context_annotations': [],
                'source': 'dummy'
            },
            {
                'id': 'dummy_9',
                'text': 'Startup funding news: Bangalore-based AI startup raises $50M Series B funding led by Sequoia Capital. They\'re building autonomous agents for customer service. Exciting times for Indian AI! #Startup #AI #Funding',
                'created_at': datetime.now().isoformat(),
                'author_username': 'startup_news',
                'author_name': 'Startup Reporter',
                'public_metrics': json.dumps({'like_count': 345, 'retweet_count': 123, 'reply_count': 45}),
                'context_annotations': [],
                'source': 'dummy'
            },
            {
                'id': 'dummy_10',
                'text': 'Congress party announces new manifesto focusing on employment and education. Rahul Gandhi to address rally in Delhi tomorrow. Key promises include job guarantee scheme. #Politics #Congress #Election',
                'created_at': datetime.now().isoformat(),
                'author_username': 'political_reporter',
                'author_name': 'Political Journalist',
                'public_metrics': json.dumps({'like_count': 567, 'retweet_count': 234, 'reply_count': 89}),
                'context_annotations': [],
                'source': 'dummy',
                'is_retweet': False
            },
            {
                'id': 'dummy_11',
                'text': 'RT @springboot: Spring Boot 3.2 released with major performance improvements and new security features! Perfect for enterprise applications. #SpringBoot #Java',
                'created_at': datetime.now().isoformat(),
                'author_username': 'tech_enthusiast',
                'author_name': 'Tech Enthusiast',
                'public_metrics': json.dumps({'like_count': 45, 'retweet_count': 12, 'reply_count': 3}),
                'context_annotations': [],
                'source': 'dummy',
                'is_retweet': True
            }
        ]
        
        for tweet in dummy_tweets:
            if 'is_retweet' not in tweet:
                tweet['is_retweet'] = tweet['text'].startswith('RT @')
        
        for tweet in dummy_tweets[:max_results]:
            self.store_tweet(tweet)
        
        return dummy_tweets[:max_results]
    
    def store_tweet(self, tweet_data):
        """Store tweet in database"""
        conn = sqlite3.connect('twitter_agent.db')
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT OR REPLACE INTO tweets 
            (id, author_username, text, created_at, public_metrics)
            VALUES (?, ?, ?, ?, ?)
        ''', (
            tweet_data['id'],
            tweet_data['author_username'],
            tweet_data['text'],
            tweet_data['created_at'],
            tweet_data['public_metrics']
        ))
        
        conn.commit()
        conn.close()

class ContentAnalyzerAgent:
    """Agent responsible for analyzing tweet content using Gemini"""
    
    def __init__(self):
        self.parser = PydanticOutputParser(pydantic_object=TweetAnalysis)
        
        self.analysis_prompt = PromptTemplate(
            input_variables=["tweet_text", "author_info", "engagement_metrics", "user_interests"],
            partial_variables={"format_instructions": self.parser.get_format_instructions()},
            template="""
            Analyze this tweet for importance, sentiment, relevance to user interests, and key information:

            Tweet: "{tweet_text}"
            Author: {author_info}
            Engagement: {engagement_metrics}

            USER INTERESTS TO MATCH AGAINST:
            {user_interests}

            SCORING GUIDELINES:

            Importance Score (1-10):
            - Breaking tech news or urgent information (8-10)
            - Industry insights, tutorials, best practices (6-8)
            - Personal updates from tech leaders (5-7)
            - General social content (1-4)

            Relevance Score (1-10) - How well this matches user interests:
            - Direct match with Java, Spring Boot, System Design, AI Agents (9-10)
            - Related backend/architecture topics (7-8)
            - General tech/programming content (5-6)
            - Tangentially related tech topics (3-4)
            - Non-tech content (1-2)

            Extract and analyze:
            1. Key topics and technologies mentioned
            2. Which specific user interests this matches
            3. Technical concepts or insights shared
            4. Whether this needs immediate attention
            5. Sentiment and overall value

            Look for:
            - Java, Spring Boot, backend development content
            - System design discussions and patterns
            - AI/ML agent frameworks (LangChain, LangGraph)
            - Software architecture and best practices
            - Performance optimization and scalability
            - New tools, frameworks, or techniques
            - Industry trends and announcements

            {format_instructions}
            """
        )
        
        self.analyzer = self.analysis_prompt | llm | self.parser
    
    def analyze_tweet(self, tweet_data):
        """Analyze a single tweet"""
        try:
            metrics = json.loads(tweet_data['public_metrics'])
            engagement_info = f"Likes: {metrics.get('like_count', 0)}, Retweets: {metrics.get('retweet_count', 0)}, Replies: {metrics.get('reply_count', 0)}"
            interests_text = self.format_user_interests()
            
            analysis = self.analyzer.invoke({
                "tweet_text": tweet_data['text'],
                "author_info": f"@{tweet_data['author_username']}",
                "engagement_metrics": engagement_info,
                "user_interests": interests_text
            })
            
            return analysis
            
        except Exception:
            return None
    
    def format_user_interests(self):
        """Format user interests for prompt inclusion"""
        formatted = []
        
        for category, interests in USER_INTERESTS.items():
            formatted.append(f"{category.upper().replace('_', ' ')}:")
            formatted.append(", ".join(interests))
            formatted.append("")  # Empty line for readability
        
        formatted.append("FOCUS: Content quality and relevance over author popularity")
        
        return "\n".join(formatted)

class PriorityClassifierAgent:
    """Agent responsible for classifying tweet priority"""
    
    def __init__(self):
        self.parser = PydanticOutputParser(pydantic_object=PriorityDecision)
        
        self.priority_prompt = PromptTemplate(
            input_variables=["tweet_analysis", "tweet_text", "author_info"],
            partial_variables={"format_instructions": self.parser.get_format_instructions()},
            template="""
            Based on this tweet analysis, determine the priority level and notification strategy:

            Tweet: "{tweet_text}"
            Author: {author_info}
            Analysis: {tweet_analysis}

            INTEREST-BASED Priority Guidelines:

            URGENT (immediate notification):
            - Relevance Score 8+ AND Importance Score 7+
            - Breaking news in any of your interest categories
            - Major announcements (tech releases, political decisions, entertainment news)
            - Critical updates affecting your interests
            - Viral content with high engagement in your areas

            IMPORTANT (hourly digest):
            - Relevance Score 6+ AND Importance Score 5+
            - Educational content, tutorials, insights
            - Industry analysis and expert opinions
            - New releases, updates, and features
            - Significant developments in your interest areas

            NORMAL (daily summary):
            - Relevance Score 4+ with decent importance
            - General discussions in your interest areas
            - News and updates with moderate impact
            - Opinion pieces and commentary
            - Entertainment and lighter content

            FILTER OUT (ignore):
            - Relevance Score < 4 AND Importance Score < 4
            - Content completely unrelated to user interests
            - Spam, promotional, or low-quality content
            - Random personal updates without broader relevance

            Focus on CONTENT QUALITY and INTEREST MATCH rather than who posted it.
            A great tech tutorial from an unknown developer should rank higher than 
            a random personal update from a famous person.

            Consider:
            1. How well content matches user's interest categories
            2. Educational or informational value
            3. Timeliness and relevance
            4. Potential impact on user's interests
            5. Content quality and depth

            {format_instructions}
            """
        )
        
        self.classifier = self.priority_prompt | llm | self.parser
    
    def classify_priority(self, tweet_data, analysis):
        """Classify tweet priority based on analysis"""
        try:
            analysis_text = f"""
            Sentiment: {analysis.sentiment}
            Topics: {', '.join(analysis.topics)}
            Importance Score: {analysis.importance_score}/10
            Relevance Score: {analysis.relevance_score}/10
            Interest Matches: {', '.join(analysis.interest_match)}
            Key Entities: {', '.join(analysis.key_entities)}
            Urgency Indicators: {', '.join(analysis.urgency_indicators)}
            Summary: {analysis.summary}
            """
            
            priority = self.classifier.invoke({
                "tweet_analysis": analysis_text,
                "tweet_text": tweet_data['text'],
                "author_info": f"@{tweet_data['author_username']}"
            })
            
            return priority
            
        except Exception:
            return None

class NarrativeTrackerAgent:
    """Agent responsible for tracking trending topics and narratives"""
    
    def __init__(self):
        self.parser = PydanticOutputParser(pydantic_object=NarrativeUpdate)
        
        self.narrative_prompt = PromptTemplate(
            input_variables=["current_tweet", "recent_context", "trending_topics"],
            partial_variables={"format_instructions": self.parser.get_format_instructions()},
            template="""
            Analyze how this tweet fits into ongoing narratives and trending topics:

            Current Tweet: "{current_tweet}"
            
            Recent Context (last 24 hours):
            {recent_context}
            
            Current Trending Topics:
            {trending_topics}

            Identify:
            1. How this tweet connects to existing stories
            2. New narratives this might be starting
            3. Shifts in sentiment or discussion
            4. Emerging trends to watch

            Focus on professional, industry, and news-related narratives.

            {format_instructions}
            """
        )
        
        self.tracker = self.narrative_prompt | llm | self.parser
    
    def track_narratives(self, tweet_data, analysis):
        """Track how this tweet fits into ongoing narratives"""
        try:
            # Get recent context from database
            recent_context = self.get_recent_context()
            trending_topics = self.get_trending_topics()
            
            narrative = self.tracker.invoke({
                "current_tweet": f"{tweet_data['text']} (by @{tweet_data['author_username']})",
                "recent_context": recent_context,
                "trending_topics": trending_topics
            })
            
            return narrative
            
        except Exception:
            return None
    
    def get_recent_context(self):
        """Get recent tweets for context"""
        conn = sqlite3.connect('twitter_agent.db')
        cursor = conn.cursor()
        
        yesterday = (datetime.now() - timedelta(days=1)).isoformat()
        cursor.execute('''
            SELECT text, author_username, analysis 
            FROM tweets 
            WHERE created_at > ? AND analysis IS NOT NULL
            ORDER BY created_at DESC 
            LIMIT 20
        ''', (yesterday,))
        
        results = cursor.fetchall()
        conn.close()
        
        context = []
        for text, author, analysis_json in results:
            if analysis_json:
                try:
                    analysis = json.loads(analysis_json)
                    context.append(f"@{author}: {text[:100]}... (Topics: {', '.join(analysis.get('topics', []))})")
                except:
                    context.append(f"@{author}: {text[:100]}...")
        
        return "\n".join(context[:10]) if context else "No recent context available"
    
    def get_trending_topics(self):
        """Get currently trending topics from recent tweets"""
        conn = sqlite3.connect('twitter_agent.db')
        cursor = conn.cursor()
        
        yesterday = (datetime.now() - timedelta(days=1)).isoformat()
        cursor.execute('''
            SELECT analysis FROM tweets 
            WHERE created_at > ? AND analysis IS NOT NULL
        ''', (yesterday,))
        
        results = cursor.fetchall()
        conn.close()
        
        all_topics = []
        for (analysis_json,) in results:
            try:
                analysis = json.loads(analysis_json)
                all_topics.extend(analysis.get('topics', []))
            except:
                continue
        
        topic_counts = {}
        for topic in all_topics:
            topic_counts[topic] = topic_counts.get(topic, 0) + 1
        
        trending = sorted(topic_counts.items(), key=lambda x: x[1], reverse=True)[:10]
        return ", ".join([f"{topic} ({count})" for topic, count in trending]) if trending else "No trending topics identified"

class NotificationOrchestratorAgent:
    """Agent responsible for managing notifications and summaries"""
    
    def __init__(self):
        self.parser = PydanticOutputParser(pydantic_object=NotificationDecision)
        
        self.notification_prompt = PromptTemplate(
            input_variables=["tweet_info", "analysis", "priority", "narrative"],
            partial_variables={"format_instructions": self.parser.get_format_instructions()},
            template="""
            Decide on notification strategy for this analyzed tweet:

            Tweet: "{tweet_info}"
            Analysis: {analysis}
            Priority: {priority}
            Narrative Context: {narrative}

            Notification Guidelines:
            - URGENT priority = immediate notification
            - IMPORTANT priority = include in hourly digest
            - NORMAL priority = daily summary only

            Create a concise, actionable notification message that highlights:
            - Why this is important
            - Key takeaway
            - Any action needed

            {format_instructions}
            """
        )
        
        self.orchestrator = self.notification_prompt | llm | self.parser
    
    def decide_notification(self, tweet_data, analysis, priority, narrative):
        """Decide on notification strategy"""
        try:
            tweet_info = f"@{tweet_data['author_username']}: {tweet_data['text']}"
            
            analysis_summary = f"""
            Sentiment: {analysis.sentiment}, Score: {analysis.importance_score}/10
            Topics: {', '.join(analysis.topics)}
            Summary: {analysis.summary}
            """
            
            priority_summary = f"""
            Level: {priority.priority_level}
            Reasoning: {priority.reasoning}
            Action Required: {priority.action_required}
            """
            
            narrative_summary = f"""
            Trending: {', '.join(narrative.trending_topics)}
            Connections: {', '.join(narrative.narrative_connections)}
            """
            
            decision = self.orchestrator.invoke({
                "tweet_info": tweet_info,
                "analysis": analysis_summary,
                "priority": priority_summary,
                "narrative": narrative_summary
            })
            
            return decision
            
        except Exception:
            return None
    
    def send_notification(self, decision, tweet_data):
        """Send notification based on decision"""
        if decision.should_notify_now:
            self.send_email_notification(decision.notification_message, tweet_data)
    
    def send_email_notification(self, message, tweet_data):
        """Send email notification"""
        try:
            # Email configuration
            smtp_server = os.getenv("SMTP_SERVER", "smtp.gmail.com")
            smtp_port = int(os.getenv("SMTP_PORT", "587"))
            email_user = os.getenv("EMAIL_USER")
            email_password = os.getenv("EMAIL_PASSWORD")
            recipient = os.getenv("NOTIFICATION_EMAIL")
            
            if not all([email_user, email_password, recipient]):
                return
            
            msg = MIMEMultipart()
            msg['From'] = email_user
            msg['To'] = recipient
            msg['Subject'] = "🚨 Twitter Alert - Urgent Tweet Detected"
            
            body = f"""
            {message}
            
            Tweet Details:
            Author: @{tweet_data['author_username']}
            Time: {tweet_data['created_at']}
            
            Full Tweet:
            {tweet_data['text']}
            
            ---
            Twitter Agent Alert System
            """
            
            msg.attach(MIMEText(body, 'plain'))
            
            server = smtplib.SMTP(smtp_server, smtp_port)
            server.starttls()
            server.login(email_user, email_password)
            server.send_message(msg)
            server.quit()
            
        except Exception:
            pass

# Main Twitter Agent Orchestrator
class TwitterAgentOrchestrator:
    """Main orchestrator that coordinates all agents in sequential pipeline"""
    
    def __init__(self):
        self.watcher = TwitterWatcherAgent()
        self.analyzer = ContentAnalyzerAgent()
        self.classifier = PriorityClassifierAgent()
        self.tracker = NarrativeTrackerAgent()
        self.orchestrator = NotificationOrchestratorAgent()
    
    def show_search_strategy(self):
        """Display what the agent will search for"""
        print("\n🎯 TIMELINE-ONLY STRATEGY:")
        print("⚠️ Limitation: 1 API call per 15 minutes")
        print("📱 Source: Your Twitter timeline (home feed)")
        print("✨ Advantage: Pre-curated content from accounts you follow")
        
        print("\n🔍 What gets analyzed:")
        print("  • Recent tweets from your timeline")
        print("  • Content filtered by your interests:")
        
        for category, interests in USER_INTERESTS.items():
            print(f"    {category.title()}: {', '.join(interests[:3])}...")
        
        print("\n⚡ Focus: Quality analysis of your curated feed")
        print("🎯 Priority: Relevance + Importance scores")
        print("📊 Filtering: Only processes tweets matching your interests")
        print("⏰ Recommendation: Run every 15+ minutes\n")
    
    def check_rate_limit_status(self):
        """Check and display rate limit guidance for free tier"""
        import os
        from datetime import datetime, timedelta
        
        # Try to read last API call time from a simple file
        rate_limit_file = "last_api_call.txt"
        
        try:
            if os.path.exists(rate_limit_file):
                with open(rate_limit_file, 'r') as f:
                    last_call_str = f.read().strip()
                    last_call = datetime.fromisoformat(last_call_str)
                    
                    time_since = datetime.now() - last_call
                    minutes_since = time_since.total_seconds() / 60
                    
                    if minutes_since < 15:
                        wait_time = 15 - minutes_since
                        print(f"⏰ RATE LIMIT WARNING:")
                        print(f"   Last API call: {minutes_since:.1f} minutes ago")
                        print(f"   Wait {wait_time:.1f} more minutes before next call")
                        print(f"   Or use dummy tweets for testing\n")
                    else:
                        print(f"✅ Rate limit OK: {minutes_since:.1f} minutes since last call\n")
            else:
                print("ℹ️ First run - no rate limit history\n")
                
        except Exception as e:
            print(f"⚠️ Could not check rate limit status: {e}\n")
    
    def record_api_call(self):
        """Record the time of API call for rate limit tracking"""
        try:
            with open("last_api_call.txt", 'w') as f:
                f.write(datetime.now().isoformat())
        except Exception as e:
            print(f"⚠️ Could not record API call time: {e}")
    
    def process_tweets(self, max_tweets=10):
        """Main processing pipeline - sequential execution"""
        print("🔄 Starting Twitter Agent Pipeline...")
        
        # Show what we're looking for
        self.show_search_strategy()
        
        # Check rate limit status
        self.check_rate_limit_status()
        
        # Step 1: Fetch tweets
        print("📡 Fetching recent tweets...")
        tweets = self.watcher.fetch_recent_tweets(max_tweets)
        print(f"✅ Fetched {len(tweets)} tweets")
        
        if not tweets:
            print("No new tweets to process")
            return
        
        # Step 2: Process each tweet through the pipeline
        processed_count = 0
        filtered_count = 0
        
        for tweet in tweets:
            print(f"\n🐦 Processing tweet from @{tweet['author_username']}")
            print(f"Tweet: {tweet['text'][:100]}...")
            
            try:
                # Step 2a: Analyze content
                print("  🧠 Analyzing content...")
                analysis = self.analyzer.analyze_tweet(tweet)
                if not analysis:
                    continue
                
                # Step 2b: Filter based on relevance (early exit for irrelevant content)
                if self.should_filter_tweet(tweet, analysis):
                    print(f"  🚫 Filtered out - Low relevance ({analysis.relevance_score}/10)")
                    filtered_count += 1
                    continue
                
                print(f"  📊 Relevance: {analysis.relevance_score}/10, Importance: {analysis.importance_score}/10")
                print(f"  🎯 Matches: {', '.join(analysis.interest_match[:3])}")
                if tweet.get('is_retweet'):
                    print(f"  🔄 Retweet detected - analyzing original content")
                
                # Step 2c: Classify priority
                print("  ⚡ Classifying priority...")
                priority = self.classifier.classify_priority(tweet, analysis)
                if not priority:
                    continue
                
                # Step 2d: Track narratives
                print("  📈 Tracking narratives...")
                narrative = self.tracker.track_narratives(tweet, analysis)
                if not narrative:
                    continue
                
                # Step 2e: Decide on notifications
                print("  📬 Deciding notifications...")
                notification_decision = self.orchestrator.decide_notification(
                    tweet, analysis, priority, narrative
                )
                if not notification_decision:
                    continue
                
                # Step 2f: Execute notification
                self.orchestrator.send_notification(notification_decision, tweet)
                
                # Step 2g: Update database
                self.update_tweet_processing(tweet['id'], analysis, priority, narrative)
                
                print(f"  ✅ Completed processing - Priority: {priority.priority_level}")
                processed_count += 1
                
            except Exception as e:
                print(f"  ❌ Error processing tweet {tweet['id']}: {e}")
                continue
        
        print(f"\n📈 Processing Summary:")
        print(f"  • Total tweets fetched: {len(tweets)}")
        print(f"  • Processed: {processed_count}")
        print(f"  • Filtered out: {filtered_count}")
        
        print("\n🎉 Pipeline completed!")
    
    def should_filter_tweet(self, tweet_data, analysis):
        """Determine if tweet should be filtered out based on relevance and quality"""
        # Filter based purely on content quality and interest match
        
        # Filter out very low relevance tweets
        if analysis.relevance_score < 4:
            return True
        
        # Filter out tweets with no interest matches
        if not analysis.interest_match or len(analysis.interest_match) == 0:
            return True
        
        # Filter out low importance + low relevance combination
        if analysis.relevance_score < 5 and analysis.importance_score < 4:
            return True
        
        # Keep tweets with good relevance or importance
        if analysis.relevance_score >= 6 or analysis.importance_score >= 6:
            return False
        
        # Keep tweets with moderate scores in both dimensions
        if analysis.relevance_score >= 5 and analysis.importance_score >= 4:
            return False
        
        return True
    
    def update_tweet_processing(self, tweet_id, analysis, priority, narrative):
        """Update database with processing results"""
        conn = sqlite3.connect('twitter_agent.db')
        cursor = conn.cursor()
        
        cursor.execute('''
            UPDATE tweets 
            SET processed = TRUE, 
                analysis = ?, 
                priority = ?, 
                narrative = ?
            WHERE id = ?
        ''', (
            json.dumps(analysis.dict()),
            json.dumps(priority.dict()),
            json.dumps(narrative.dict()),
            tweet_id
        ))
        
        conn.commit()
        conn.close()
    
    def generate_daily_summary(self):
        """Generate daily summary of processed tweets and send via email"""
        conn = sqlite3.connect('twitter_agent.db')
        cursor = conn.cursor()
        
        today = datetime.now().date().isoformat()
        cursor.execute('''
            SELECT id, text, author_username, analysis, priority, narrative, created_at
            FROM tweets 
            WHERE date(created_at) = ? AND processed = TRUE
            ORDER BY json_extract(priority, '$.priority_level') DESC
        ''', (today,))
        
        results = cursor.fetchall()
        conn.close()
        
        if not results:
            return
        
        # Organize by priority
        urgent_tweets = []
        important_tweets = []
        normal_tweets = []
        
        for tweet_id, text, author, analysis_json, priority_json, narrative_json, created_at in results:
            try:
                priority = json.loads(priority_json)
                analysis = json.loads(analysis_json)
                
                tweet_summary = {
                    'id': tweet_id,
                    'text': text,
                    'author': author,
                    'summary': analysis.get('summary', ''),
                    'topics': analysis.get('topics', []),
                    'importance': analysis.get('importance_score', 0),
                    'relevance': analysis.get('relevance_score', 0),
                    'created_at': created_at,
                    'link': f"https://twitter.com/{author}/status/{tweet_id}"
                }
                
                if priority['priority_level'] == 'URGENT':
                    urgent_tweets.append(tweet_summary)
                elif priority['priority_level'] == 'IMPORTANT':
                    important_tweets.append(tweet_summary)
                else:
                    normal_tweets.append(tweet_summary)
                    
            except Exception:
                continue
        
        # Generate summary text with full tweets
        summary_text = f"""📅 DAILY TWITTER SUMMARY - {datetime.now().strftime('%Y-%m-%d')}

🚨 URGENT TWEETS ({len(urgent_tweets)}):
{self._format_full_tweet_list(urgent_tweets)}

⚠️ IMPORTANT TWEETS ({len(important_tweets)}):
{self._format_full_tweet_list(important_tweets)}

📝 NORMAL TWEETS ({len(normal_tweets)} - showing top 5):
{self._format_full_tweet_list(normal_tweets[:5])}

📊 SUMMARY:
• Total tweets processed: {len(results)}
• Urgent: {len(urgent_tweets)} | Important: {len(important_tweets)} | Normal: {len(normal_tweets)}

---
Generated by Twitter Agent at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
        
        self.send_daily_summary_email(summary_text, len(results), len(urgent_tweets), len(important_tweets), urgent_tweets, important_tweets, normal_tweets)
        
        return summary_text
    
    def send_daily_summary_email(self, summary_text, total_tweets, urgent_count, important_count, urgent_tweets, important_tweets, normal_tweets):
        """Send daily summary via email"""
        try:
            # Email configuration
            smtp_server = os.getenv("SMTP_SERVER", "smtp.gmail.com")
            smtp_port = int(os.getenv("SMTP_PORT", "587"))
            email_user = os.getenv("EMAIL_USER")
            email_password = os.getenv("EMAIL_PASSWORD")
            recipient = os.getenv("NOTIFICATION_EMAIL")
            
            if not all([email_user, email_password, recipient]):
                return
            
            # Create email
            msg = MIMEMultipart()
            msg['From'] = email_user
            msg['To'] = recipient
            msg['Subject'] = f"📊 Daily Twitter Summary - {datetime.now().strftime('%Y-%m-%d')} ({total_tweets} tweets)"
            
            # Create HTML version with clickable links
            html_body = f"""
            <html>
            <body style="font-family: Arial, sans-serif; line-height: 1.6; color: #333;">
                <h2 style="color: #1DA1F2;">📅 Daily Twitter Summary</h2>
                <p><strong>Date:</strong> {datetime.now().strftime('%Y-%m-%d')}</p>
                
                <div style="background-color: #f8f9fa; padding: 15px; border-radius: 5px; margin: 10px 0;">
                    <h3 style="color: #dc3545;">🚨 Urgent Tweets: {urgent_count}</h3>
                    <h3 style="color: #fd7e14;">⚠️ Important Tweets: {important_count}</h3>
                    <h3 style="color: #28a745;">📊 Total Processed: {total_tweets}</h3>
                </div>
                
                <div style="background-color: #ffffff; padding: 20px; border: 1px solid #dee2e6; border-radius: 5px;">
                    {self._generate_html_tweet_content(urgent_tweets, important_tweets, normal_tweets[:5])}
                </div>
                
                <hr style="margin: 20px 0;">
                <p style="color: #6c757d; font-size: 12px;">
                    Generated by Twitter Agent at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}<br>
                    This is an automated daily summary of your Twitter timeline analysis.<br>
                    Click the tweet links to view them directly on Twitter.
                </p>
            </body>
            </html>
            """
            
            # Attach both plain text and HTML versions
            msg.attach(MIMEText(summary_text, 'plain'))
            msg.attach(MIMEText(html_body, 'html'))
            
            # Send email
            server = smtplib.SMTP(smtp_server, smtp_port)
            server.starttls()
            server.login(email_user, email_password)
            server.send_message(msg)
            server.quit()
            
        except Exception:
            pass
    
    def _format_tweet_list(self, tweets):
        """Format tweet list for summary (legacy method)"""
        if not tweets:
            return "  None\n"
        
        formatted = []
        for tweet in tweets[:10]:  # Limit to top 10
            formatted.append(f"  • @{tweet['author']}: {tweet['summary']}")
            if tweet['topics']:
                formatted.append(f"    Topics: {', '.join(tweet['topics'][:3])}")
        
        return "\n".join(formatted) + "\n"
    
    def _format_full_tweet_list(self, tweets):
        """Format tweet list with full content and links"""
        if not tweets:
            return "  None\n\n"
        
        formatted = []
        for i, tweet in enumerate(tweets[:20], 1):  # Limit to top 20
            # Format timestamp
            try:
                tweet_time = datetime.fromisoformat(tweet['created_at'].replace('Z', '+00:00'))
                time_str = tweet_time.strftime('%H:%M')
            except:
                time_str = "Unknown"
            
            formatted.append(f"\n{i}. @{tweet['author']} • {time_str}")
            formatted.append(f"   📊 Relevance: {tweet.get('relevance', 0)}/10 | Importance: {tweet['importance']}/10")
            
            # Add topics if available
            if tweet.get('topics'):
                formatted.append(f"   🏷️ Topics: {', '.join(tweet['topics'][:4])}")
            
            # Full tweet text (truncate if very long)
            tweet_text = tweet['text']
            if len(tweet_text) > 280:
                tweet_text = tweet_text[:277] + "..."
            
            formatted.append(f"   💬 Tweet: {tweet_text}")
            formatted.append(f"   🔗 Link: {tweet['link']}")
            formatted.append("")  # Empty line for spacing
        
        return "\n".join(formatted)
    
    def _generate_html_tweet_content(self, urgent_tweets, important_tweets, normal_tweets):
        """Generate HTML formatted tweet content for email"""
        html_content = []
        
        # Urgent tweets
        if urgent_tweets:
            html_content.append('<h3 style="color: #dc3545;">🚨 URGENT TWEETS</h3>')
            for i, tweet in enumerate(urgent_tweets, 1):
                html_content.append(self._format_html_tweet(tweet, i))
        
        # Important tweets  
        if important_tweets:
            html_content.append('<h3 style="color: #fd7e14;">⚠️ IMPORTANT TWEETS</h3>')
            for i, tweet in enumerate(important_tweets, 1):
                html_content.append(self._format_html_tweet(tweet, i))
        
        # Normal tweets
        if normal_tweets:
            html_content.append('<h3 style="color: #28a745;">📝 NORMAL TWEETS (Top 5)</h3>')
            for i, tweet in enumerate(normal_tweets, 1):
                html_content.append(self._format_html_tweet(tweet, i))
        
        return "\n".join(html_content)
    
    def _format_html_tweet(self, tweet, index):
        """Format individual tweet for HTML email"""
        # Format timestamp
        try:
            tweet_time = datetime.fromisoformat(tweet['created_at'].replace('Z', '+00:00'))
            time_str = tweet_time.strftime('%H:%M')
        except:
            time_str = "Unknown"
        
        # Truncate tweet text if too long
        tweet_text = tweet['text']
        if len(tweet_text) > 280:
            tweet_text = tweet_text[:277] + "..."
        
        # Escape HTML characters
        tweet_text = tweet_text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        
        # Format topics
        topics_html = ""
        if tweet.get('topics'):
            topics_html = f"<br><span style='color: #6c757d;'>🏷️ Topics: {', '.join(tweet['topics'][:4])}</span>"
        
        return f"""
        <div style="border-left: 3px solid #1DA1F2; padding-left: 15px; margin: 15px 0; background-color: #f8f9fa; padding: 10px; border-radius: 5px;">
            <div style="font-weight: bold; color: #1DA1F2;">
                {index}. @{tweet['author']} • {time_str}
                <span style="float: right; font-size: 12px; color: #6c757d;">
                    📊 {tweet.get('relevance', 0)}/10 | {tweet['importance']}/10
                </span>
            </div>
            {topics_html}
            <div style="margin: 8px 0; font-size: 14px;">
                💬 {tweet_text}
            </div>
            <div style="margin-top: 8px;">
                <a href="{tweet['link']}" style="color: #1DA1F2; text-decoration: none; font-weight: bold;">
                    🔗 View Tweet on Twitter →
                </a>
            </div>
        </div>
        """

# Test function for email notifications
def test_email_notification():
    """Test email notification setup"""
    orchestrator = NotificationOrchestratorAgent()
    
    # Create a mock tweet for testing
    test_tweet = {
        'id': 'test_123',
        'text': 'Testing Twitter Agent email notifications - Java Spring Boot system design tutorial!',
        'author_username': 'test_user',
        'author_name': 'Test User',
        'created_at': datetime.now().isoformat()
    }
    
    test_message = """
    🚨 TEST NOTIFICATION 🚨
    
    This is a test of your Twitter Agent email notification system.
    If you receive this email, your setup is working correctly!
    
    The system detected a high-priority tweet about Java and Spring Boot.
    """
    
    orchestrator.send_email_notification(test_message, test_tweet)

# Continuous Agent Runner
class ContinuousTwitterAgent:
    """24/7 Twitter Agent that runs continuously"""
    
    def __init__(self, fetch_interval_minutes=15):
        self.agent = TwitterAgentOrchestrator()
        self.fetch_interval = fetch_interval_minutes * 60  # Convert to seconds
        self.running = False
        self.last_daily_summary = datetime.now().date()
        self.setup_logging()
    
    def setup_logging(self):
        """Setup logging for 24/7 operation"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('twitter_agent.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        
    def start_continuous_monitoring(self):
        """Start 24/7 monitoring with intelligent scheduling"""
        self.running = True
        
        try:
            while self.running:
                cycle_start = datetime.now()
                
                try:
                    if self.should_fetch_tweets():
                        self.agent.process_tweets(max_tweets=40)
                        self.check_daily_summary()
                        
                except Exception:
                    pass
                
                cycle_duration = (datetime.now() - cycle_start).total_seconds()
                sleep_time = max(0, self.fetch_interval - cycle_duration)
                
                if sleep_time > 0:
                    time.sleep(sleep_time)
                    
        except KeyboardInterrupt:
            self.running = False
        except Exception:
            pass
    
    def should_fetch_tweets(self):
        """Check if we should fetch tweets based on rate limits"""
        try:
            if os.path.exists("last_api_call.txt"):
                with open("last_api_call.txt", 'r') as f:
                    last_call_str = f.read().strip()
                    last_call = datetime.fromisoformat(last_call_str)
                    
                    time_since = datetime.now() - last_call
                    minutes_since = time_since.total_seconds() / 60
                    
                    if minutes_since < 15:
                        return False
            
            return True
            
        except Exception:
            return True
    
    def check_daily_summary(self):
        """Generate daily summary if it's a new day"""
        current_date = datetime.now().date()
        
        if current_date > self.last_daily_summary:
            try:
                self.agent.generate_daily_summary()
                self.last_daily_summary = current_date
            except Exception:
                pass
    
    def stop(self):
        """Stop the continuous monitoring"""
        self.running = False

# Main execution
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        
        if sys.argv[1] == "daemon" or sys.argv[1] == "continuous":
            # Start continuous monitoring
            interval = int(sys.argv[2]) if len(sys.argv) > 2 else 15
            continuous_agent = ContinuousTwitterAgent(fetch_interval_minutes=interval)
            continuous_agent.start_continuous_monitoring()
        elif sys.argv[1] == "once":
            # Single run
            agent = TwitterAgentOrchestrator()
            agent.process_tweets(max_tweets=40)
            agent.generate_daily_summary()
        elif sys.argv[1] == "test-email":
            # Test email functionality
            test_email_notification()
        elif sys.argv[1] == "test-summary":
            # Test daily summary email
            agent = TwitterAgentOrchestrator()
            agent.generate_daily_summary()
    else:
        # Default: Single run
        agent = TwitterAgentOrchestrator()
        agent.process_tweets(max_tweets=40)
        agent.generate_daily_summary()
